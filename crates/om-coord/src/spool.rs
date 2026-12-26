//! The spool bus: the two-way bus and the tap between `om-loop` processes
//! (card section 3.4, "a spool directory for om-loop processes").
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-3, from
//! evidence/review/coord-r22.txt (sections 3.4 and 5). No source file is
//! carried.
//!
//! # Layout
//!
//! A spool is a directory with one directory per agent, and in each three
//! queues:
//!
//! ```text
//! ROOT/AGENT/up/    the agent's messages to the coordinator (proposal, done)
//! ROOT/AGENT/down/  the coordinator's messages to the agent (nudge, order,
//!                   answer, cancel)
//! ROOT/AGENT/tap/   the agent's sealed chain entries, one tap frame each
//!                   (`coordinator::tap_frame`: body_len:u32 body digest:32)
//! ROOT/.seat/in/    the seat's acts (packet EDGE-4), only when the seat is
//!                   on
//! ```
//!
//! Each queue has one writer: the agent writes `up/` and `tap/`, the
//! coordinator `down/`, the edge's [`SeatWriter`] `.seat/in/`. Every message or frame is one file named
//!
//! ```text
//! name = seq "-" hex
//! seq  = 10 decimal digits, from 0000000001, the file's place in its queue
//! hex  = 64 lowercase hex digits, the SHA-256 of the file's bytes
//! ```
//!
//! The writer writes the bytes to `.tmp-<name>` in the same directory,
//! syncs them, then links that file to `<name>` (a link never replaces a
//! file that exists, so a second writer of the same place is refused) and
//! removes the temporary name. A reader never sees half a file: a name of
//! the form above exists only once its bytes are whole. Readers skip
//! `.tmp-` names, take files in sequence order from the next they have not
//! taken, and refuse, naming the file: a name of any other form, a
//! sequence number of 0, two files of one place, a gap (a file whose place
//! is past the next while the next is missing, in a second listing too: see
//! `Queue::read_listed`), and bytes whose SHA-256 is not the name's.
//!
//! An agent's spool must be empty when its endpoint opens: files already
//! there belong to another run. The coordinator's side creates the agents'
//! directories and requires them empty too, except when it is reopened
//! after a coordinator that died ([`SpoolCoordinator::reopen`]).
//!
//! # Delivery down is by place (finding H-01, 2026-12-23)
//!
//! The coordinator writes down message `seq` at place `seq`, the place its
//! chain's `Sent` entry names. A write of a place that already holds a file
//! of the same bytes is a delivery done before ([`Delivery::AlreadyThere`]),
//! not a second message; a place held by other bytes, or a place past the
//! next, is refused. A `.tmp-` file of the place, left by a coordinator that
//! died writing it, is removed first. So sending a recorded message again
//! after a crash can neither duplicate it nor put another in its place.
//! Each new name is made durable by syncing the directory after the link.
//!
//! # The wait
//!
//! [`SpoolEndpoint`]'s `wait` polls `down/` and, while nothing has come and
//! the time asked is not spent, sleeps in steps of at most
//! [`WAIT_STEP_MILLIS`]. The loop never sleeps itself; its port may, and
//! this one does: the coordinator is another process.

use super::coordinator::{tap_frame, CoordinatorBus, Delivery};
use super::line::Place;
use om_harness::agent::ports::BusPort;
use om_harness::agent::{LoopLog, LoopReceipt, LOOP_LOG_MAGIC, LOOP_LOG_VERSION};
use om_harness::digest::sha256;
use om_ir::digest::{unhex, Digest32};
use om_ir::OmError;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// The longest sleep of one step of a wait.
pub const WAIT_STEP_MILLIS: u64 = 10;
/// The digits of a file's place in its queue.
pub const SEQ_DIGITS: usize = 10;
/// The prefix of a file being written.
const TMP: &str = ".tmp-";

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.coord.spool: {what} ({detail})"))
}

fn name(agent: &[u8]) -> String {
    String::from_utf8_lossy(agent).into_owned()
}

fn valid_agent(agent: &[u8]) -> bool {
    !agent.is_empty()
        && agent.len() <= 64
        && agent
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
}

/// The name of the file at place `seq` holding bytes of digest `digest`.
pub fn file_name(seq: u64, digest: &Digest32) -> String {
    format!("{seq:0width$}-{digest}", width = SEQ_DIGITS)
}

/// A file's place and digest from its name, or `None` when the name is
/// not of the form.
pub fn parse_name(text: &str) -> Option<(u64, Digest32)> {
    let (seq, hex) = text.split_once('-')?;
    if seq.len() != SEQ_DIGITS || !seq.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let digest = Digest32(unhex(hex)?);
    Some((seq.parse().ok()?, digest))
}

/// One queue: its directory and the place of the next file to take or
/// write, from 1.
#[derive(Debug)]
struct Queue {
    dir: PathBuf,
    next: u64,
}

/// The files of a queue by place, each with the digest its name holds.
type Listed = BTreeMap<u64, (Digest32, PathBuf)>;

impl Queue {
    /// Creates the directory if missing; it must hold no file.
    fn open_empty(dir: PathBuf, whose: &str) -> Result<Queue, OmError> {
        fs::create_dir_all(&dir).map_err(|e| {
            refuse(
                "cannot create a spool queue",
                format!("{}: {e}", dir.display()),
            )
        })?;
        let held = fs::read_dir(&dir)
            .map_err(|e| {
                refuse(
                    "cannot list a spool queue",
                    format!("{}: {e}", dir.display()),
                )
            })?
            .next()
            .is_some();
        if held {
            return Err(refuse(
                "a spool queue already holds files: it belongs to another run; use an empty spool",
                format!("{whose}, dir={}", dir.display()),
            ));
        }
        Ok(Queue { dir, next: 1 })
    }

    /// A queue read from its first file, with no check that it is empty.
    fn reader(dir: PathBuf) -> Queue {
        Queue { dir, next: 1 }
    }

    fn write(&mut self, bytes: &[u8]) -> Result<Digest32, OmError> {
        let digest = self.write_file(self.next, bytes)?;
        self.next += 1;
        Ok(digest)
    }

    /// Writes `bytes` at place `seq` (module text, "Delivery down is by
    /// place"). The queue's own reading place is not moved.
    fn write_at(&mut self, seq: u64, bytes: &[u8]) -> Result<Delivery, OmError> {
        let digest = sha256(bytes);
        let mut held_before = seq == 1;
        let listing = fs::read_dir(&self.dir).map_err(|e| {
            refuse(
                "cannot list a spool queue",
                format!("{}: {e}", self.dir.display()),
            )
        })?;
        for entry in listing {
            let entry = entry.map_err(|e| {
                refuse(
                    "cannot list a spool queue",
                    format!("{}: {e}", self.dir.display()),
                )
            })?;
            let file = entry.file_name();
            let Some((place, held)) = file.to_str().and_then(parse_name) else {
                continue;
            };
            if place + 1 == seq {
                held_before = true;
            }
            if place != seq {
                continue;
            }
            if held != digest {
                return Err(refuse(
                    "another message holds this place of the queue",
                    format!("file={}, seq={seq}", entry.path().display()),
                ));
            }
            let bytes_held = fs::read(entry.path()).map_err(|e| {
                refuse(
                    "cannot read a spool file",
                    format!("file={}, cause={e}", entry.path().display()),
                )
            })?;
            if sha256(&bytes_held) != digest {
                return Err(refuse(
                    "a spool file's bytes are not the digest its name holds",
                    format!("file={}", entry.path().display()),
                ));
            }
            return Ok(Delivery::AlreadyThere);
        }
        if !held_before {
            return Err(refuse(
                "a message for a place past the next of its queue",
                format!("dir={}, seq={seq}", self.dir.display()),
            ));
        }
        let tmp = self.dir.join(format!("{TMP}{}", file_name(seq, &digest)));
        match fs::remove_file(&tmp) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(refuse(
                    "cannot remove a temporary spool file a dead writer left",
                    format!("file={}, cause={e}", tmp.display()),
                ))
            }
        }
        self.write_file(seq, bytes)?;
        Ok(Delivery::Written)
    }

    fn write_file(&mut self, seq: u64, bytes: &[u8]) -> Result<Digest32, OmError> {
        let digest = sha256(bytes);
        let final_name = file_name(seq, &digest);
        let target = self.dir.join(&final_name);
        let tmp = self.dir.join(format!("{TMP}{final_name}"));
        let fault = |what: &str, e: std::io::Error| {
            refuse(what, format!("file={}, cause={e}", target.display()))
        };
        {
            let mut f = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)
                .map_err(|e| fault("cannot create a spool file's temporary name", e))?;
            f.write_all(bytes)
                .map_err(|e| fault("cannot write a spool file", e))?;
            f.sync_all()
                .map_err(|e| fault("cannot sync a spool file", e))?;
        }
        // A link never replaces a file: a second writer of this place is
        // refused here, not silently overwritten.
        fs::hard_link(&tmp, &target).map_err(|e| {
            fault(
                "cannot give a spool file its name (is another writer at this place?)",
                e,
            )
        })?;
        fs::remove_file(&tmp)
            .map_err(|e| fault("cannot remove a spool file's temporary name", e))?;
        fs::File::open(&self.dir)
            .and_then(|d| d.sync_all())
            .map_err(|e| fault("cannot sync a spool queue's directory", e))?;
        Ok(digest)
    }

    /// Removes the `.tmp-` files of this queue (its writer died).
    fn remove_stale(&self) -> Result<u32, OmError> {
        let mut n = 0;
        let listing = fs::read_dir(&self.dir).map_err(|e| {
            refuse(
                "cannot list a spool queue",
                format!("{}: {e}", self.dir.display()),
            )
        })?;
        for entry in listing.flatten() {
            if entry.file_name().to_string_lossy().starts_with(TMP) {
                fs::remove_file(entry.path()).map_err(|e| {
                    refuse(
                        "cannot remove a temporary spool file a dead writer left",
                        format!("file={}, cause={e}", entry.path().display()),
                    )
                })?;
                n += 1;
            }
        }
        Ok(n)
    }

    /// Every whole file from the next place on, in order, each checked.
    fn read_new(&mut self) -> Result<Vec<Vec<u8>>, OmError> {
        self.read_listed(Queue::list)
    }

    /// The files from the next place on, by place, as one listing gives them.
    fn list(&self) -> Result<Listed, OmError> {
        let listing = match fs::read_dir(&self.dir) {
            Ok(l) => l,
            Err(e) => {
                return Err(refuse(
                    "cannot list a spool queue",
                    format!("{}: {e}", self.dir.display()),
                ))
            }
        };
        let mut found = Listed::new();
        for entry in listing {
            let entry = entry.map_err(|e| {
                refuse(
                    "cannot list a spool queue",
                    format!("{}: {e}", self.dir.display()),
                )
            })?;
            let path = entry.path();
            let file = entry.file_name();
            let Some(text) = file.to_str() else {
                return Err(refuse(
                    "a spool file's name is not UTF-8",
                    format!("file={}", path.display()),
                ));
            };
            if text.starts_with(TMP) {
                continue;
            }
            let Some((seq, digest)) = parse_name(text).filter(|(seq, _)| *seq >= 1) else {
                return Err(refuse(
                    "a spool file is not named SEQ-DIGEST (10 digits from 0000000001, a dash, 64 lowercase hex digits)",
                    format!("file={}", path.display()),
                ));
            };
            if seq < self.next {
                continue;
            }
            if let Some((_, other)) = found.insert(seq, (digest, path.clone())) {
                return Err(refuse(
                    "two spool files hold one place in their queue",
                    format!("files={} and {}", other.display(), path.display()),
                ));
            }
        }
        Ok(found)
    }

    /// A listing is not one moment. A long folder is read in several parts,
    /// and a file named meanwhile is in it or not (POSIX, `readdir`): place
    /// `n` may be missing where `n + 1`, named after it, is there. A name is
    /// never taken back, so a listing that begins now has every place before
    /// the last one seen. A place missing there too is a gap, and what the
    /// second listing has past that last one is left for the next reading.
    fn read_listed(
        &mut self,
        mut list: impl FnMut(&Queue) -> Result<Listed, OmError>,
    ) -> Result<Vec<Vec<u8>>, OmError> {
        let mut found = list(self)?;
        if let Some((&last, _)) = found.last_key_value() {
            if found.len() as u64 != last - self.next + 1 {
                found = list(self)?;
                found.retain(|seq, _| *seq <= last);
            }
        }
        let mut out = Vec::with_capacity(found.len());
        for (seq, (digest, path)) in found {
            if seq != self.next {
                return Err(refuse(
                    "a spool queue has a gap: a file is past the next place while the next is missing",
                    format!("file={}, next={}", path.display(), self.next),
                ));
            }
            let bytes = fs::read(&path).map_err(|e| {
                refuse(
                    "cannot read a spool file",
                    format!("file={}, cause={e}", path.display()),
                )
            })?;
            let computed = sha256(&bytes);
            if computed != digest {
                return Err(refuse(
                    "a spool file's bytes are not the digest its name holds",
                    format!("file={}, computed={computed}", path.display()),
                ));
            }
            out.push(bytes);
            self.next += 1;
        }
        Ok(out)
    }
}

fn agent_dir(root: &Path, agent: &[u8]) -> Result<PathBuf, OmError> {
    if !valid_agent(agent) {
        return Err(refuse(
            "an agent's name is not 1 to 64 bytes of [A-Za-z0-9_-]",
            format!("agent={}", name(agent)),
        ));
    }
    Ok(root.join(name(agent)))
}

/// One agent's end of a spool: the loop's [`BusPort`].
#[derive(Debug)]
pub struct SpoolEndpoint {
    agent: Vec<u8>,
    identity: Digest32,
    up: Queue,
    down: Queue,
    tap: Queue,
}

impl SpoolEndpoint {
    /// The endpoint of `agent` under the spool `root`. Creates the agent's
    /// queues when missing; each must hold no file.
    pub fn open(root: &Path, agent: &[u8]) -> Result<SpoolEndpoint, OmError> {
        let dir = agent_dir(root, agent)?;
        let whose = format!("agent={}", name(agent));
        for q in ["up", "down", "tap"] {
            Queue::open_empty(dir.join(q), &whose)?;
        }
        Ok(SpoolEndpoint::of(agent, &dir))
    }

    fn of(agent: &[u8], dir: &Path) -> SpoolEndpoint {
        let mut id = b"om-coord-spool-endpoint-v1\0".to_vec();
        id.extend_from_slice(agent);
        let queue = |of: &str| Queue::reader(dir.join(of));
        SpoolEndpoint {
            agent: agent.to_vec(),
            identity: sha256(&id),
            up: queue("up"),
            down: queue("down"),
            tap: queue("tap"),
        }
    }

    /// The endpoint of an agent that goes on from the start of a turn
    /// (packet TEAM-STEP). `shared` is its chain before that turn, and the
    /// queues must hold what a run has made and been given by then, laid
    /// there by [`lay`] and the coordinator: the tap those entries, the up
    /// queue the messages they name as sent, the down queue at least those
    /// they name as taken in.
    pub fn reopen(
        root: &Path,
        agent: &[u8],
        shared: &[LoopReceipt],
    ) -> Result<SpoolEndpoint, OmError> {
        let dir = agent_dir(root, agent)?;
        let place = Place::before(0, shared);
        let tapped = match dir.join("tap").is_dir() {
            true => read_tap_chain(root, agent)?,
            false => None,
        };
        if tapped.map(|t| t.head()) != shared.last().map(|e| e.digest()) {
            return Err(refuse(
                "the agent's tap does not hold its entries before the turn: a coordinated run \
                 goes on only with its coordinator, by `om-loop dispatch --from`",
                format!("agent={}, dir={}", name(agent), dir.display()),
            ));
        }
        let queue = |of: &str, held: &[Digest32], whole: bool| {
            let mut queue = Queue::reader(dir.join(of));
            let there: Vec<Digest32> = queue.read_new()?.iter().map(|m| sha256(m)).collect();
            if !there.starts_with(held) || (whole && there.len() != held.len()) {
                return Err(refuse(
                    "a spool queue does not hold the agent's messages before the turn",
                    format!("agent={}, queue={of}", name(agent)),
                ));
            }
            queue.next = held.len() as u64 + 1;
            Ok(queue)
        };
        Ok(SpoolEndpoint {
            up: queue("up", &place.sent, true)?,
            down: queue("down", &place.taken, false)?,
            tap: Queue {
                dir: dir.join("tap"),
                next: shared.len() as u64 + 1,
            },
            ..SpoolEndpoint::of(agent, &dir)
        })
    }

    pub fn agent(&self) -> &[u8] {
        &self.agent
    }
}

/// Lays in the empty spool `to` what `agent` had tapped and sent at `place`,
/// from the spool `from` of its finished run (packet TEAM-STEP). With no
/// place its queues are made and stay empty.
pub fn lay(from: &Path, to: &Path, agent: &[u8], place: Option<&Place>) -> Result<(), OmError> {
    let (old, new) = (agent_dir(from, agent)?, agent_dir(to, agent)?);
    let whose = format!("agent={}", name(agent));
    for of in ["up", "down", "tap"] {
        let mut queue = Queue::open_empty(new.join(of), &whose)?;
        let Some(place) = place.filter(|_| of != "down") else {
            continue;
        };
        let held = Queue::reader(old.join(of)).read_new()?;
        let n = match (place.turn, of) {
            (None, _) => held.len(),
            (Some(_), "tap") => place.entries,
            (Some(_), _) => place.sent.len(),
        };
        for bytes in held.iter().take(n) {
            queue.write(bytes)?;
        }
    }
    Ok(())
}

impl BusPort for SpoolEndpoint {
    /// Binds the agent's name, not the spool's path: a run's record does
    /// not depend on where its spool is.
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn send(&mut self, message: &[u8]) -> Result<(), OmError> {
        self.up.write(message).map(|_| ())
    }

    fn poll(&mut self) -> Result<Vec<Vec<u8>>, OmError> {
        self.down.read_new()
    }

    fn wait(&mut self, millis: u64) -> Result<Vec<Vec<u8>>, OmError> {
        let start = Instant::now();
        let limit = Duration::from_millis(millis);
        loop {
            let got = self.down.read_new()?;
            let spent = start.elapsed();
            if !got.is_empty() || spent >= limit {
                return Ok(got);
            }
            let step = (limit - spent).min(Duration::from_millis(WAIT_STEP_MILLIS));
            std::thread::sleep(step);
        }
    }

    /// Writes the entry's tap frame to `tap/`; it must be the next entry of
    /// the chain (entry `seq` is the file at place `seq + 1`).
    fn sealed(&mut self, entry: &LoopReceipt) -> Result<(), OmError> {
        if entry.body().seq + 1 != self.tap.next {
            return Err(refuse(
                "a sealed entry is not the next of this agent's tap",
                format!(
                    "agent={}, seq={}, next_place={}",
                    name(&self.agent),
                    entry.body().seq,
                    self.tap.next
                ),
            ));
        }
        self.tap.write(&tap_frame(entry)).map(|_| ())
    }
}

struct AgentQueues {
    up: Queue,
    down: Queue,
    tap: Queue,
}

/// The coordinator's side of a spool: [`CoordinatorBus`] over the agents'
/// directories.
pub struct SpoolCoordinator {
    root: PathBuf,
    agents: BTreeMap<Vec<u8>, AgentQueues>,
    /// Packet EDGE-4: the seat queue `ROOT/.seat/in/`, when the seat is on.
    seat: Option<Queue>,
}

/// The directory of the seat queue under a spool's root. Its name cannot be
/// an agent's (an agent's has no `.`).
pub const SEAT_DIR: &str = ".seat";

fn seat_queue_dir(root: &Path) -> PathBuf {
    root.join(SEAT_DIR).join("in")
}

impl SpoolCoordinator {
    /// Creates each agent's queues under `root`; each must hold no file.
    /// Refuses no agent or an agent named twice.
    pub fn open(root: &Path, agents: &[Vec<u8>]) -> Result<SpoolCoordinator, OmError> {
        if agents.is_empty() {
            return Err(refuse("a spool with no agent", "agents=0"));
        }
        let mut map = BTreeMap::new();
        for a in agents {
            let dir = agent_dir(root, a)?;
            let whose = format!("agent={}", name(a));
            let q = AgentQueues {
                up: Queue::open_empty(dir.join("up"), &whose)?,
                down: Queue::open_empty(dir.join("down"), &whose)?,
                tap: Queue::open_empty(dir.join("tap"), &whose)?,
            };
            if map.insert(a.clone(), q).is_some() {
                return Err(refuse("a spool names an agent twice", whose));
            }
        }
        Ok(SpoolCoordinator {
            root: root.to_path_buf(),
            agents: map,
            seat: None,
        })
    }

    /// Packet EDGE-4: opens the seat queue `ROOT/.seat/in/`, which must
    /// hold no file. Only for a coordinator whose policy has the seat on;
    /// the edge's [`SeatWriter`] refuses a spool without it.
    pub fn with_seat(mut self) -> Result<SpoolCoordinator, OmError> {
        self.seat = Some(Queue::open_empty(seat_queue_dir(&self.root), "seat")?);
        Ok(self)
    }

    /// Packet EDGE-4: the seat queue of a spool whose coordinator died,
    /// read from the act after the `taken` ones its chain's `Seat` entries
    /// name. The queue must exist.
    pub fn reopen_seat(mut self, taken: u32) -> Result<SpoolCoordinator, OmError> {
        let dir = seat_queue_dir(&self.root);
        if !dir.is_dir() {
            return Err(refuse(
                "a spool reopened after a crash lacks its seat queue",
                format!("dir={}", dir.display()),
            ));
        }
        self.seat = Some(Queue {
            dir,
            next: u64::from(taken) + 1,
        });
        Ok(self)
    }

    /// The coordinator's side of a spool whose coordinator died, opened
    /// again: each agent's tap is read from the entry after the `tap_read`
    /// entries its chain says were read, its up queue from the message
    /// after the `up_taken` ones, and the `.tmp-` files the dead coordinator
    /// left in the down queues are removed (it is their only writer). Every
    /// queue must exist. Returns the side and the count of files removed.
    pub fn reopen(
        root: &Path,
        positions: &[super::coordinator::BusPosition],
    ) -> Result<(SpoolCoordinator, u32), OmError> {
        if positions.is_empty() {
            return Err(refuse("a spool with no agent", "agents=0"));
        }
        let mut map = BTreeMap::new();
        let mut removed = 0;
        for p in positions {
            let dir = agent_dir(root, &p.agent)?;
            for q in ["up", "down", "tap"] {
                if !dir.join(q).is_dir() {
                    return Err(refuse(
                        "a spool reopened after a crash lacks a queue",
                        format!("agent={}, dir={}", name(&p.agent), dir.join(q).display()),
                    ));
                }
            }
            let q = AgentQueues {
                up: Queue {
                    dir: dir.join("up"),
                    next: u64::from(p.up_taken) + 1,
                },
                down: Queue {
                    dir: dir.join("down"),
                    next: 1,
                },
                tap: Queue {
                    dir: dir.join("tap"),
                    next: p.tap_read + 1,
                },
            };
            removed += q.down.remove_stale()?;
            if map.insert(p.agent.clone(), q).is_some() {
                return Err(refuse(
                    "a spool names an agent twice",
                    format!("agent={}", name(&p.agent)),
                ));
            }
        }
        Ok((
            SpoolCoordinator {
                root: root.to_path_buf(),
                agents: map,
                seat: None,
            },
            removed,
        ))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn queues(&mut self, agent: &[u8]) -> Result<&mut AgentQueues, OmError> {
        self.agents.get_mut(agent).ok_or_else(|| {
            refuse(
                "no such agent on this spool",
                format!("agent={}", name(agent)),
            )
        })
    }
}

impl CoordinatorBus for SpoolCoordinator {
    fn send_down(&mut self, agent: &[u8], seq: u32, message: &[u8]) -> Result<Delivery, OmError> {
        self.queues(agent)?.down.write_at(u64::from(seq), message)
    }

    fn take_up(&mut self, agent: &[u8]) -> Result<Vec<Vec<u8>>, OmError> {
        self.queues(agent)?.up.read_new()
    }

    fn tap(&mut self, agent: &[u8]) -> Result<Vec<Vec<u8>>, OmError> {
        self.queues(agent)?.tap.read_new()
    }

    fn take_seat(&mut self) -> Result<Vec<Vec<u8>>, OmError> {
        match &mut self.seat {
            Some(q) => q.read_new(),
            None => Err(refuse(
                "the coordinator's policy has the seat on and its spool has no seat queue; \
                 open the spool with_seat",
                format!("root={}", self.root.display()),
            )),
        }
    }
}

/// The edge's end of a spool's seat queue (packet EDGE-4): the queue's one
/// writer. It writes each act at the place its `seq` names, which must be
/// the next, so an act already in the queue is refused and no place ever
/// holds a second act.
pub struct SeatWriter {
    queue: Queue,
}

impl SeatWriter {
    /// Opens the seat queue of the spool at `root`, which the coordinator
    /// made ([`SpoolCoordinator::with_seat`]); refused when there is none
    /// (that run has no seat). The next place is the one after the whole
    /// acts already there, each checked as the reader checks it.
    pub fn open(root: &Path) -> Result<SeatWriter, OmError> {
        let dir = seat_queue_dir(root);
        if !dir.is_dir() {
            return Err(refuse(
                "this spool has no seat queue: the run's coordinator has the seat off",
                format!("dir={}", dir.display()),
            ));
        }
        let held = Queue::reader(dir.clone()).read_new()?;
        for (i, bytes) in held.iter().enumerate() {
            let act = super::seat::SeatAct::decode(bytes)?;
            if act.seq as usize != i + 1 {
                return Err(refuse(
                    "a seat act is not at the place its sequence number names",
                    format!("place={}, seq={}", i + 1, act.seq),
                ));
            }
        }
        Ok(SeatWriter {
            queue: Queue {
                dir,
                next: held.len() as u64 + 1,
            },
        })
    }

    /// The sequence number the next act must carry.
    pub fn next_seq(&self) -> u32 {
        u32::try_from(self.queue.next).unwrap_or(u32::MAX)
    }

    /// Writes `act`, which must be the next, at its place.
    pub fn write(&mut self, act: &super::seat::SeatAct) -> Result<Digest32, OmError> {
        if u64::from(act.seq) != self.queue.next {
            return Err(refuse(
                "a seat act is not the queue's next",
                format!("seq={}, next={}", act.seq, self.queue.next),
            ));
        }
        let bytes = act.encode()?;
        self.queue.write_at(u64::from(act.seq), &bytes)?;
        self.queue.next += 1;
        Ok(sha256(&bytes))
    }
}

/// The chain an agent's tap holds, read from its first file and verified
/// as a loop log (every frame's digest, `seq` and `prev`, the order of a
/// run) against the digest its last frame carries. `None` when the tap
/// holds no file (the agent never opened).
pub fn read_tap_chain(root: &Path, agent: &[u8]) -> Result<Option<LoopLog>, OmError> {
    let dir = agent_dir(root, agent)?.join("tap");
    let frames = Queue::reader(dir.clone()).read_new()?;
    let Some(last) = frames.last() else {
        return Ok(None);
    };
    if last.len() < 36 {
        return Err(refuse(
            "a tap frame is shorter than its length and digest",
            format!("dir={}, place={}", dir.display(), frames.len()),
        ));
    }
    let mut head = [0u8; 32];
    head.copy_from_slice(&last[last.len() - 32..]);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(LOOP_LOG_MAGIC);
    bytes.extend_from_slice(&LOOP_LOG_VERSION.to_le_bytes());
    for f in &frames {
        bytes.extend_from_slice(f);
    }
    LoopLog::decode_verified(&bytes, Digest32(head))
        .map(Some)
        .map_err(|e| {
            refuse(
                "an agent's tap is not a verified chain",
                format!("agent={}, dir={}, cause={e}", name(agent), dir.display()),
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct Dir(PathBuf);

    impl Drop for Dir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).ok();
        }
    }

    fn dir(tag: &str) -> Dir {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        Dir(std::env::temp_dir().join(format!("om-coord-spool-{}-{n}-{tag}", std::process::id())))
    }

    fn agents() -> Vec<Vec<u8>> {
        vec![b"a".to_vec(), b"b".to_vec()]
    }

    fn act(seq: u32) -> super::super::seat::SeatAct {
        super::super::seat::SeatAct {
            principal: Digest32([7; 32]),
            seq,
            agent: b"a".to_vec(),
            kind: super::super::seat::SeatKind::Cancel,
        }
    }

    #[test]
    fn the_seat_queue_has_one_writer_and_is_read_once_and_after_a_crash() {
        let root = dir("seat");
        // A spool without a seat refuses the writer, and its coordinator
        // refuses to take from a seat it does not have.
        let mut plain = SpoolCoordinator::open(&root.0, &agents()).unwrap();
        let e = SeatWriter::open(&root.0).err().unwrap().to_string();
        assert!(e.contains("no seat queue"), "{e}");
        let e = plain.take_seat().unwrap_err().to_string();
        assert!(e.contains("open the spool with_seat"), "{e}");
        let mut c = plain.with_seat().unwrap();
        let mut w = SeatWriter::open(&root.0).unwrap();
        assert_eq!(w.next_seq(), 1);
        let e = w.write(&act(2)).unwrap_err().to_string();
        assert!(e.contains("not the queue's next"), "{e}");
        w.write(&act(1)).unwrap();
        w.write(&act(2)).unwrap();
        let got = c.take_seat().unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(
            super::super::seat::SeatAct::decode(&got[1]).unwrap(),
            act(2)
        );
        assert!(c.take_seat().unwrap().is_empty());
        // A writer opened again continues after the acts there.
        let mut w = SeatWriter::open(&root.0).unwrap();
        assert_eq!(w.next_seq(), 3);
        w.write(&act(3)).unwrap();
        // A coordinator reopened after a crash that took one act reads the
        // rest.
        let positions: Vec<_> = agents()
            .into_iter()
            .map(|agent| super::super::coordinator::BusPosition {
                agent,
                tap_read: 0,
                up_taken: 0,
            })
            .collect();
        let (re, _) = SpoolCoordinator::reopen(&root.0, &positions).unwrap();
        let mut re = re.reopen_seat(1).unwrap();
        let got = re.take_seat().unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(super::super::seat::SeatAct::decode(&got[0]).unwrap().seq, 2);
        // An act whose place disagrees with its number is refused by the
        // writer that opens over it.
        let file = fs::read_dir(root.0.join(SEAT_DIR).join("in"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.to_string_lossy().contains("0000000003-"))
            .unwrap();
        fs::remove_file(&file).unwrap();
        let bytes = act(4).encode().unwrap();
        fs::write(
            root.0
                .join(SEAT_DIR)
                .join("in")
                .join(file_name(3, &sha256(&bytes))),
            &bytes,
        )
        .unwrap();
        let e = SeatWriter::open(&root.0).err().unwrap().to_string();
        assert!(
            e.contains("not at the place its sequence number names"),
            "{e}"
        );
    }

    #[test]
    fn names_round_trip_and_other_forms_are_refused() {
        let d = sha256(b"x");
        let n = file_name(7, &d);
        assert_eq!(n.len(), SEQ_DIGITS + 1 + 64);
        assert!(n.starts_with("0000000007-"));
        assert_eq!(parse_name(&n), Some((7, d)));
        for bad in [
            "7-00",
            "000000007-0000000000000000000000000000000000000000000000000000000000000000",
            "0000000007-000000000000000000000000000000000000000000000000000000000000000",
            "0000000007-000000000000000000000000000000000000000000000000000000000000000A",
            "0000000007_0000000000000000000000000000000000000000000000000000000000000000",
            "notes.txt",
        ] {
            assert_eq!(parse_name(bad), None, "{bad}");
        }
    }

    #[test]
    fn messages_go_each_way_in_order_once() {
        let root = dir("ways");
        let mut c = SpoolCoordinator::open(&root.0, &agents()).unwrap();
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        let mut b = SpoolEndpoint::open(&root.0, b"b").unwrap();
        c.send_down(b"a", 1, b"one").unwrap();
        c.send_down(b"a", 2, b"two").unwrap();
        c.send_down(b"b", 1, b"three").unwrap();
        assert_eq!(a.poll().unwrap(), vec![b"one".to_vec(), b"two".to_vec()]);
        assert!(a.poll().unwrap().is_empty());
        assert_eq!(b.wait(0).unwrap(), vec![b"three".to_vec()]);
        a.send(b"up-1").unwrap();
        a.send(b"up-2").unwrap();
        assert!(c.take_up(b"b").unwrap().is_empty());
        assert_eq!(
            c.take_up(b"a").unwrap(),
            vec![b"up-1".to_vec(), b"up-2".to_vec()]
        );
        assert!(c.take_up(b"a").unwrap().is_empty());
        // Each file is named by its place and the digest of its bytes.
        let up = root.0.join("a/up");
        assert!(up.join(file_name(1, &sha256(b"up-1"))).is_file());
        assert!(up.join(file_name(2, &sha256(b"up-2"))).is_file());
        assert!(c.take_up(b"z").is_err());
        assert_ne!(a.identity(), b.identity());
    }

    #[test]
    fn a_wait_sleeps_in_steps_until_something_comes_or_the_time_is_spent() {
        let root = dir("wait");
        let mut c = SpoolCoordinator::open(&root.0, &agents()).unwrap();
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        let t = Instant::now();
        assert!(a.wait(40).unwrap().is_empty());
        assert!(t.elapsed() >= Duration::from_millis(40));
        let writer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            c.send_down(b"a", 1, b"late").unwrap();
        });
        let t = Instant::now();
        assert_eq!(a.wait(10_000).unwrap(), vec![b"late".to_vec()]);
        assert!(t.elapsed() < Duration::from_millis(5_000));
        writer.join().unwrap();
    }

    /// The file of a place may be missing from a listing it was named during.
    #[test]
    fn a_file_that_one_listing_missed_is_no_gap() {
        let root = dir("listing");
        let mut w = Queue::open_empty(root.0.clone(), "test").unwrap();
        for n in 1..=5 {
            w.write(&[n]).unwrap();
        }
        let mut r = Queue::reader(root.0.clone());
        // Reads by listings that lack the places named, in turn, and says how
        // many were asked for.
        let mut read = |lacks: &[&[u64]]| {
            let mut asked = 0;
            let got = r.read_listed(|q| {
                let mut l = q.list()?;
                l.retain(|seq, _| !lacks[asked].contains(seq));
                asked += 1;
                Ok(l)
            });
            (got.map_err(|e| e.to_string()), asked)
        };
        // Place 1 is missed, then place 4, which is past what was seen first.
        assert_eq!(
            read(&[&[1, 3, 4, 5], &[4]]),
            (Ok(vec![vec![1], vec![2]]), 2)
        );
        // The end alone is missing: that is no gap, and it comes next time.
        assert_eq!(read(&[&[5]]), (Ok(vec![vec![3], vec![4]]), 1));
        assert_eq!(read(&[&[]]), (Ok(vec![vec![5]]), 1));
        assert_eq!(read(&[&[]]), (Ok(vec![]), 1));
        w.write(&[6]).unwrap();
        w.write(&[7]).unwrap();
        // Missing twice, it is one.
        let (e, asked) = read(&[&[6], &[6]]);
        assert!(e.unwrap_err().contains("has a gap") && asked == 2);
    }

    /// The same with nothing put in the way: an agent that writes bursts while
    /// the coordinator looks as often as a dispatch does. Before a missed file
    /// was looked for again, this failed within 5 s (ONE_MIND §8.4.34).
    #[test]
    #[ignore = "a trial of 40 s; run it by name after a change of the reader"]
    fn a_long_queue_is_read_while_its_writer_writes() {
        let root = dir("bursts");
        let agent = b"a".to_vec();
        let mut c = SpoolCoordinator::open(&root.0, std::slice::from_ref(&agent)).unwrap();
        let mut end = SpoolEndpoint::open(&root.0, &agent).unwrap();
        for _ in 0..1000 {
            end.send(b"before").unwrap();
        }
        let stop = Instant::now() + Duration::from_secs(40);
        let (mut read, mut sent) = (0, 1000);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                while Instant::now() < stop {
                    for _ in 0..4 {
                        end.send(b"burst").unwrap();
                        sent += 1;
                    }
                    std::thread::sleep(Duration::from_millis(37));
                }
            });
            while !writer.is_finished() {
                std::thread::sleep(Duration::from_millis(10));
                read += c.take_up(&agent).unwrap().len();
            }
        });
        read += c.take_up(&agent).unwrap().len();
        assert_eq!(read, sent);
        println!("{read} messages, each read once");
    }

    #[test]
    fn readers_refuse_gaps_bad_names_and_digest_mismatches_naming_the_file() {
        let root = dir("refuse");
        let mut c = SpoolCoordinator::open(&root.0, &agents()).unwrap();
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        let down = root.0.join("a/down");
        // A file being written is skipped.
        fs::write(
            down.join(format!("{TMP}{}", file_name(1, &sha256(b"x")))),
            b"x",
        )
        .unwrap();
        assert!(a.poll().unwrap().is_empty());
        // A gap: place 2 with place 1 missing.
        let two = down.join(file_name(2, &sha256(b"y")));
        fs::write(&two, b"y").unwrap();
        let e = a.poll().unwrap_err().to_string();
        assert!(
            e.contains("gap") && e.contains(&two.display().to_string()),
            "{e}"
        );
        fs::remove_file(&two).unwrap();
        // Bytes that are not the name's digest.
        let one = down.join(file_name(1, &sha256(b"z")));
        fs::write(&one, b"not z").unwrap();
        let e = a.poll().unwrap_err().to_string();
        assert!(
            e.contains("not the digest") && e.contains(&one.display().to_string()),
            "{e}"
        );
        fs::remove_file(&one).unwrap();
        // A name of another form.
        let odd = down.join("note.txt");
        fs::write(&odd, b"n").unwrap();
        let e = a.poll().unwrap_err().to_string();
        assert!(e.contains("SEQ-DIGEST") && e.contains("note.txt"), "{e}");
        fs::remove_file(&odd).unwrap();
        // Place 0.
        let zero = down.join(file_name(0, &sha256(b"q")));
        fs::write(&zero, b"q").unwrap();
        assert!(a.poll().unwrap_err().to_string().contains("SEQ-DIGEST"));
        fs::remove_file(&zero).unwrap();
        // Clean again: the coordinator's write is taken.
        // The dead writer's temporary file of place 1 is removed first.
        assert_eq!(c.send_down(b"a", 1, b"ok").unwrap(), Delivery::Written);
        assert_eq!(a.poll().unwrap(), vec![b"ok".to_vec()]);
        // The same place with the same bytes again was delivered before:
        // no second file, nothing new to read.
        assert_eq!(c.send_down(b"a", 1, b"ok").unwrap(), Delivery::AlreadyThere);
        assert!(a.poll().unwrap().is_empty());
        // A place another message holds, and a place past the next, are
        // refused.
        let taken = down.join(file_name(2, &sha256(b"again")));
        fs::write(&taken, b"again").unwrap();
        let e = c.send_down(b"a", 2, b"other").unwrap_err().to_string();
        assert!(e.contains("another message holds"), "{e}");
        let e = c.send_down(b"a", 9, b"far").unwrap_err().to_string();
        assert!(e.contains("past the next"), "{e}");
    }

    #[test]
    fn a_reopened_coordinator_side_reads_on_from_its_positions_and_clears_tmp_files() {
        use super::super::coordinator::BusPosition;
        let root = dir("reopen");
        let mut c = SpoolCoordinator::open(&root.0, &agents()).unwrap();
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        a.send(b"u1").unwrap();
        a.send(b"u2").unwrap();
        assert_eq!(c.take_up(b"a").unwrap().len(), 2);
        c.send_down(b"a", 1, b"d1").unwrap();
        let stale = root
            .0
            .join("a/down")
            .join(format!("{TMP}{}", file_name(2, &sha256(b"d2"))));
        fs::write(&stale, b"d").unwrap();
        drop(c);
        // The chain says one up message was taken: the second is read again.
        let pos = |agent: &[u8], up_taken| BusPosition {
            agent: agent.to_vec(),
            tap_read: 0,
            up_taken,
        };
        let (mut c, removed) =
            SpoolCoordinator::reopen(&root.0, &[pos(b"a", 1), pos(b"b", 0)]).unwrap();
        assert_eq!(removed, 1);
        assert!(!stale.exists());
        assert_eq!(c.take_up(b"a").unwrap(), vec![b"u2".to_vec()]);
        assert_eq!(c.send_down(b"a", 1, b"d1").unwrap(), Delivery::AlreadyThere);
        assert_eq!(c.send_down(b"a", 2, b"d2").unwrap(), Delivery::Written);
        assert_eq!(a.poll().unwrap(), vec![b"d1".to_vec(), b"d2".to_vec()]);
        assert!(SpoolCoordinator::reopen(&root.0, &[pos(b"zz", 0)]).is_err());
    }

    #[test]
    fn a_spool_that_already_holds_files_is_refused() {
        let root = dir("held");
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        a.send(b"x").unwrap();
        let e = SpoolEndpoint::open(&root.0, b"a").unwrap_err().to_string();
        assert!(e.contains("another run"), "{e}");
        let e = SpoolCoordinator::open(&root.0, &agents())
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("another run"), "{e}");
        assert!(SpoolEndpoint::open(&root.0, b"a b").is_err());
        assert!(SpoolCoordinator::open(&root.0, &[]).is_err());
    }
}
