//! `ARES_ROOT/edge.log`: what was done at the edge, one chained entry per act
//! (packet EDGE-2, ONE_MIND.md §3.4.2.1).
//!
//! There are five acts. A closed run added to the root: it fixes the run's
//! id, its folder, the plan it ran under and the head its record had, so a
//! folder that is changed or exchanged later is no longer that run. A run
//! replayed: who asked, which run, the verdict and the digest of the answer.
//! A run started: who asked, for which plan of the library, the digest of the
//! request and the program's; its folder is named by its id. And that run
//! ended: the head and the plan of its record, or why it has none. An act on
//! the seat of a run under way: who, its number in the seat's queue and the
//! digest it has there, written before it is put there; an act that could not
//! be put there may be followed by another of its number.
//!
//! ```text
//! header  "om-ares-edge-acts" u16 version
//! frame   u32 len | body | SHA-256("om-ares-edge-act-v1" body)
//! body    u64 seq (from 0) | prev:32 | kind:u8 | principal:32
//!         | u8 len, name | run:32 | what the kind has
//! kind 1  added     head:32 | plan:32 | u8 len, folder
//! kind 2  replayed  verdict:u8 (1 pass, 2 fail, 3 not run) | answer:32
//! kind 3  started   library:32 | request:32 | program:32
//! kind 4  ended     u8 how: 1 closed, then head:32 | plan:32; 2 not started,
//!                   3 not closed, 4 its wall, 5 the edge stopped
//! kind 5  seat      number:u32 (from 1) | act:32
//! ```
//!
//! Little-endian. `prev` is the frame before, the header's digest for the
//! first. `principal` is the digest of the credential the principals file
//! gives for `name`. Who added a run is what the person at the keyboard said
//! (`--as`): nobody showed a token, so it is claimed and not proven. Who asked
//! for a replay, a start or a seat's act showed theirs at the gate; the end of a run stands
//! under the one who started it. Whoever may write the root may
//! write this file whole again; it is not signed.
//!
//! Provenance: written in this repository (packet EDGE-2, 2026-12-25). No
//! source file is carried.

use std::fs::{File, TryLockError};
use std::io::Write;
use std::path::Path;

use om_gate::{CredentialDigest, Principal, Role};

use crate::sha256 as sha;
use crate::view::{Digest, LegVerdict, RunId};

const MAGIC: &[u8] = b"om-ares-edge-acts";
const VERSION: u16 = 1;
const HEADER: usize = MAGIC.len() + 2;
const DOMAIN: &[u8] = b"om-ares-edge-act-v1";
const RUN_DOMAIN: &[u8] = b"om-ares-run-v1";
const START_DOMAIN: &[u8] = b"om-ares-started-run-v1";
const ADDED: u8 = 1;
const REPLAYED: u8 = 2;
const STARTED: u8 = 3;
const ENDED: u8 = 4;
const SEATED: u8 = 5;
/// The most acts on the seat of one run.
pub const MAX_SEAT_ACTS: u32 = 256;
/// The longest name of a run's folder.
pub const MAX_FOLDER_BYTES: usize = 128;
/// What every body has, and the least a kind adds to it.
const COMMON: usize = 8 + 32 + 1 + 32 + 1 + 32;
const MIN_BODY: usize = COMMON + 1;
/// A text's length is one byte.
const MAX_BODY: usize = COMMON + 3 * 32 + 2 * u8::MAX as usize;

/// A closed run added to the root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Added {
    pub seq: u64,
    /// The digest of the credential of the one named.
    pub principal: Digest,
    pub name: String,
    pub run: RunId,
    /// The head of the run's record when it was added.
    pub head: Digest,
    pub plan: Digest,
    /// The run's folder, a plain name under `ARES_ROOT/runs`.
    pub folder: String,
}

/// What [`Acts::add`] is told; the rest of an entry follows from its place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewRun {
    pub principal: Digest,
    pub name: String,
    pub head: Digest,
    pub plan: Digest,
    pub folder: String,
}

/// A run of the root replayed for a principal the gate let in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Replayed {
    pub seq: u64,
    pub principal: Digest,
    pub name: String,
    pub run: RunId,
    pub verdict: LegVerdict,
    /// The digest of the answer's body, as it was sent.
    pub answer: Digest,
}

/// What [`Acts::start`] is told.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewStart {
    pub principal: Digest,
    pub name: String,
    /// The plan's digest in the plan library.
    pub library: Digest,
    /// The digest of the request's body, as it came.
    pub request: Digest,
    /// The digest of the program that runs it.
    pub program: Digest,
}

/// A run started here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Started {
    pub seq: u64,
    pub principal: Digest,
    pub name: String,
    pub run: RunId,
    pub library: Digest,
    pub request: Digest,
    pub program: Digest,
    /// `None`: nothing says that it ended.
    pub ended: Option<How>,
}

/// An act on the seat of a run under way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seated {
    pub seq: u64,
    pub principal: Digest,
    pub name: String,
    pub run: RunId,
    /// Its place in the seat's queue, from 1.
    pub number: u32,
    /// The SHA-256 of the act as it stands in that queue, by which the
    /// coordinator's chain names it. The words are not here.
    pub act: Digest,
}

/// How a started run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// Its record is whole: the head and the plan it holds.
    Closed { head: Digest, plan: Digest },
    /// The program was not started.
    NotStarted,
    /// The program ended and left no record that is closed and verifies.
    NotClosed,
    /// Stopped at the wall its plan gives, with no closed record.
    Wall,
    /// Stopped with the edge, or found without an end when the edge started
    /// again, with no closed record.
    EdgeStopped,
}

impl Started {
    /// The run's folder under `ARES_ROOT/runs`.
    pub fn folder(&self) -> String {
        Digest(self.run.0).to_string()
    }

    /// The run as one that was added, once its record is whole.
    pub fn added(&self) -> Option<Added> {
        let Some(How::Closed { head, plan }) = self.ended else {
            return None;
        };
        Some(Added {
            seq: self.seq,
            principal: self.principal,
            name: self.name.clone(),
            run: self.run,
            head,
            plan,
            folder: self.folder(),
        })
    }
}

/// The end of the started run `run`, under the one who started it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Ended {
    seq: u64,
    principal: Digest,
    name: String,
    run: RunId,
    how: How,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Act {
    Added(Added),
    Replayed(Replayed),
    Started(Started),
    Ended(Ended),
    Seated(Seated),
}

/// The ends that have no more than their byte.
const HOWS: [(u8, How); 4] = [
    (2, How::NotStarted),
    (3, How::NotClosed),
    (4, How::Wall),
    (5, How::EdgeStopped),
];
const CLOSED: u8 = 1;

const VERDICTS: [(u8, LegVerdict); 3] = [
    (1, LegVerdict::Pass),
    (2, LegVerdict::Fail),
    (3, LegVerdict::NotRun),
];

fn at(what: &str, detail: impl std::fmt::Display) -> String {
    format!("edge.acts: {what} ({detail})")
}

/// The id of a run: its place among the acts and what was added there.
fn run_id(seq: u64, principal: &Digest, plan: &Digest, head: &Digest) -> RunId {
    let seq = seq.to_le_bytes();
    RunId(sha(&[RUN_DOMAIN, &seq, &principal.0, &plan.0, &head.0]))
}

/// The id of a started run, which stands before there is anything of it.
fn start_id(seq: u64, new: &NewStart) -> RunId {
    let seq = seq.to_le_bytes();
    RunId(sha(&[
        START_DOMAIN,
        &seq,
        &new.principal.0,
        &new.library.0,
        &new.request.0,
        &new.program.0,
    ]))
}

/// A folder's name that can be nothing but one: letters, digits, `.`, `_`
/// and `-`, not starting with a dot.
pub fn plain_folder(name: &str) -> bool {
    (1..=MAX_FOLDER_BYTES).contains(&name.len())
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

/// The gate's own rule for a principal's name.
fn plain_principal(name: &str) -> bool {
    Principal::new(Role::Viewer, name, CredentialDigest::of(b"")).is_some()
}

fn header() -> Vec<u8> {
    [MAGIC, &VERSION.to_le_bytes()].concat()
}

fn encode(act: &Act, prev: &[u8; 32]) -> Vec<u8> {
    let (kind, seq, principal, name, run) = match act {
        Act::Added(a) => (ADDED, a.seq, &a.principal, &a.name, &a.run),
        Act::Replayed(r) => (REPLAYED, r.seq, &r.principal, &r.name, &r.run),
        Act::Started(s) => (STARTED, s.seq, &s.principal, &s.name, &s.run),
        Act::Ended(e) => (ENDED, e.seq, &e.principal, &e.name, &e.run),
        Act::Seated(s) => (SEATED, s.seq, &s.principal, &s.name, &s.run),
    };
    let mut b = Vec::with_capacity(MAX_BODY);
    b.extend_from_slice(&seq.to_le_bytes());
    b.extend_from_slice(prev);
    b.push(kind);
    b.extend_from_slice(&principal.0);
    b.push(name.len() as u8);
    b.extend_from_slice(name.as_bytes());
    b.extend_from_slice(&run.0);
    match act {
        Act::Added(a) => {
            b.extend_from_slice(&a.head.0);
            b.extend_from_slice(&a.plan.0);
            b.push(a.folder.len() as u8);
            b.extend_from_slice(a.folder.as_bytes());
        }
        Act::Replayed(r) => {
            let byte = VERDICTS.iter().find(|v| v.1 == r.verdict);
            b.push(byte.expect("every verdict has its byte").0);
            b.extend_from_slice(&r.answer.0);
        }
        Act::Started(s) => {
            b.extend_from_slice(&s.library.0);
            b.extend_from_slice(&s.request.0);
            b.extend_from_slice(&s.program.0);
        }
        Act::Ended(e) => match e.how {
            How::Closed { head, plan } => {
                b.push(CLOSED);
                b.extend_from_slice(&head.0);
                b.extend_from_slice(&plan.0);
            }
            how => {
                let byte = HOWS.iter().find(|h| h.1 == how);
                b.push(byte.expect("every end has its byte").0);
            }
        },
        Act::Seated(s) => {
            b.extend_from_slice(&s.number.to_le_bytes());
            b.extend_from_slice(&s.act.0);
        }
    }
    b
}

struct Cut<'a>(&'a [u8]);

impl<'a> Cut<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let (head, rest) = self.0.split_at_checked(n).ok_or("it ends early")?;
        self.0 = rest;
        Ok(head)
    }
    fn digest(&mut self) -> Result<[u8; 32], &'static str> {
        Ok(self.take(32)?.try_into().expect("32 bytes"))
    }
    fn text(&mut self) -> Result<String, &'static str> {
        let len = self.take(1)?[0] as usize;
        let text = self.take(len)?.to_vec();
        String::from_utf8(text).map_err(|_| "a name is not UTF-8")
    }
}

fn decode(body: &[u8], seq: u64, prev: &[u8; 32]) -> Result<Act, &'static str> {
    let mut c = Cut(body);
    if c.take(8)? != seq.to_le_bytes() {
        return Err("its seq is not the next");
    }
    if c.digest()? != *prev {
        return Err("prev is not the entry before it");
    }
    let kind = c.take(1)?[0];
    let principal = Digest(c.digest()?);
    let name = c.text()?;
    let run = RunId(c.digest()?);
    if !plain_principal(&name) {
        return Err("a name that no writer gives");
    }
    let act = match kind {
        ADDED => {
            let head = Digest(c.digest()?);
            let plan = Digest(c.digest()?);
            let folder = c.text()?;
            if !plain_folder(&folder) {
                return Err("a name that no writer gives");
            }
            if run != run_id(seq, &principal, &plan, &head) {
                return Err("the run's id is not the one its entry gives");
            }
            Act::Added(Added {
                seq,
                principal,
                name,
                run,
                head,
                plan,
                folder,
            })
        }
        REPLAYED => {
            let byte = c.take(1)?[0];
            let verdict = VERDICTS.iter().find(|v| v.0 == byte);
            Act::Replayed(Replayed {
                seq,
                principal,
                name,
                run,
                verdict: verdict.ok_or("an unknown verdict")?.1,
                answer: Digest(c.digest()?),
            })
        }
        STARTED => {
            let new = NewStart {
                principal,
                name,
                library: Digest(c.digest()?),
                request: Digest(c.digest()?),
                program: Digest(c.digest()?),
            };
            if run != start_id(seq, &new) {
                return Err("the run's id is not the one its entry gives");
            }
            Act::Started(started(seq, run, new))
        }
        ENDED => {
            let how = match c.take(1)?[0] {
                CLOSED => How::Closed {
                    head: Digest(c.digest()?),
                    plan: Digest(c.digest()?),
                },
                byte => {
                    let how = HOWS.iter().find(|h| h.0 == byte);
                    how.ok_or("an unknown end")?.1
                }
            };
            Act::Ended(Ended {
                seq,
                principal,
                name,
                run,
                how,
            })
        }
        SEATED => Act::Seated(Seated {
            seq,
            principal,
            name,
            run,
            number: u32::from_le_bytes(c.take(4)?.try_into().expect("4 bytes")),
            act: Digest(c.digest()?),
        }),
        _ => return Err("an unknown kind"),
    };
    if !c.0.is_empty() {
        return Err("bytes after its end");
    }
    Ok(act)
}

fn started(seq: u64, run: RunId, new: NewStart) -> Started {
    Started {
        seq,
        principal: new.principal,
        name: new.name,
        run,
        library: new.library,
        request: new.request,
        program: new.program,
        ended: None,
    }
}

#[derive(Debug)]
struct Read {
    added: Vec<Added>,
    replayed: Vec<Replayed>,
    started: Vec<Started>,
    seated: Vec<Seated>,
    entries: u64,
    head: [u8; 32],
    /// Bytes of whole frames, the header's among them.
    whole: usize,
}

/// Every whole frame, checked. Bytes after the last one are a frame cut
/// short: the caller compares [`Read::whole`] with what it gave.
fn verify(bytes: &[u8]) -> Result<Read, String> {
    if bytes.get(..HEADER) != Some(&header()[..]) {
        return Err(at("not an edge log of version 1", "offset=0"));
    }
    let mut read = Read {
        added: Vec::new(),
        replayed: Vec::new(),
        started: Vec::new(),
        seated: Vec::new(),
        entries: 0,
        head: sha(&[&header()]),
        whole: HEADER,
    };
    loop {
        let rest = &bytes[read.whole..];
        let Some(len) = rest.first_chunk::<4>() else {
            return Ok(read);
        };
        let len = u32::from_le_bytes(*len) as usize;
        let seq = read.entries;
        let whole = read.whole;
        let fault = |what: &str| at(what, format!("entry={seq}, offset={whole}"));
        if !(MIN_BODY..=MAX_BODY).contains(&len) {
            return Err(fault("an entry of a length none has"));
        }
        let Some(frame) = rest.get(4..4 + len + 32) else {
            return Ok(read);
        };
        let (body, named) = frame.split_at(len);
        let digest = sha(&[DOMAIN, body]);
        if digest != named {
            return Err(fault("the entry's digest does not match it"));
        }
        let act = decode(body, seq, &read.head).map_err(fault)?;
        read.fits(&act).map_err(fault)?;
        read.take(act);
        read.head = digest;
        read.whole += 4 + len + 32;
    }
}

impl Read {
    /// The runs that can be read: added, or started and closed.
    fn whole_runs(&self) -> impl Iterator<Item = Added> + '_ {
        let started = self.started.iter().filter_map(Started::added);
        self.added.iter().cloned().chain(started)
    }

    /// The run whose folder or record this is. The folder of a run that was
    /// started is its own whatever became of it.
    fn taken(&self, folder: &str, head: &Digest) -> Option<RunId> {
        let started = self.started.iter().find(|s| s.folder() == folder);
        let same = |a: &Added| a.folder == folder || a.head == *head;
        started
            .map(|s| s.run)
            .or_else(|| self.whole_runs().find(same).map(|a| a.run))
    }

    /// Whether `act` may follow what is here. The one rule for what is read
    /// and what is written.
    fn fits(&self, act: &Act) -> Result<(), &'static str> {
        match act {
            Act::Added(act) => match self.taken(&act.folder, &act.head) {
                Some(_) => Err("a run that was added before"),
                None => Ok(()),
            },
            Act::Replayed(act) => match self.whole_runs().any(|a| a.run == act.run) {
                true => Ok(()),
                false => Err("a replay of a run that was not whole before it"),
            },
            // Its id holds its place, so no other has it.
            Act::Started(_) => Ok(()),
            Act::Ended(e) => match self.started.iter().find(|s| s.run == e.run) {
                None => Err("the end of a run that was not started before it"),
                Some(s) if s.ended.is_some() => Err("a second end of one run"),
                Some(s) if (s.principal, &s.name) != (e.principal, &e.name) => {
                    Err("an end under another than the one who started the run")
                }
                Some(_) => Ok(()),
            },
            Act::Seated(act) => {
                let run = self.started.iter().find(|s| s.run == act.run);
                if run.is_none_or(|s| s.ended.is_some()) {
                    return Err("an act on the seat of a run that is not under way");
                }
                let last = self.seated.iter().rfind(|s| s.run == act.run);
                let last = last.map_or(0, |s| s.number);
                let next = act.number == last || Some(act.number) == last.checked_add(1);
                match next && (1..=MAX_SEAT_ACTS).contains(&act.number) {
                    true => Ok(()),
                    false => Err("a seat's act out of its place"),
                }
            }
        }
    }

    fn take(&mut self, act: Act) {
        self.entries += 1;
        match act {
            Act::Added(a) => self.added.push(a),
            Act::Replayed(r) => self.replayed.push(r),
            Act::Started(s) => self.started.push(s),
            Act::Ended(e) => {
                let of = self.started.iter_mut().find(|s| s.run == e.run);
                of.expect("fits() found it").ended = Some(e.how);
            }
            Act::Seated(s) => self.seated.push(s),
        }
    }
}

/// The acts of one root, read and held: while this lives no other process
/// adds to them.
#[derive(Debug)]
pub struct Acts {
    /// Its lock is what is held.
    file: File,
    read: Read,
    /// Bytes of an entry cut short, which were cut off at the opening.
    torn: usize,
    /// An append failed: the file may end in part of an entry, so nothing is
    /// added until it is opened again.
    broken: bool,
}

impl Acts {
    /// The acts in `path`, made when it is not there. What an earlier writer
    /// left unfinished is cut off, and [`Acts::torn`] says how much that was:
    /// whoever asked for that act was never told it was done.
    pub fn open(path: &Path) -> Result<Acts, String> {
        let (mut file, _) = om_private::append_own(path)?;
        file.try_lock().map_err(|e| match e {
            TryLockError::WouldBlock => at(
                "another om-ares holds the log; one that serves it must stop before a run is added",
                format!("file={}", path.display()),
            ),
            TryLockError::Error(e) => at("cannot lock the log", e),
        })?;
        // Read under the lock: what is checked is what is added to.
        let mut bytes = std::fs::read(path).map_err(|e| at("cannot read the log", e))?;
        if bytes.is_empty() {
            bytes = header();
            file.write_all(&bytes)
                .and_then(|()| file.sync_all())
                .and_then(|()| File::open(path.parent().unwrap_or(Path::new(".")))?.sync_all())
                .map_err(|e| at("cannot write the log's header", e))?;
        }
        let read = verify(&bytes)?;
        let torn = bytes.len() - read.whole;
        if torn > 0 {
            file.set_len(read.whole as u64)
                .and_then(|()| file.sync_all())
                .map_err(|e| at("cannot cut an unfinished entry", e))?;
        }
        Ok(Acts {
            file,
            read,
            torn,
            broken: false,
        })
    }

    /// The runs that were added, in order.
    pub fn added(&self) -> &[Added] {
        &self.read.added
    }

    /// The replays, in order.
    pub fn replays(&self) -> &[Replayed] {
        &self.read.replayed
    }

    /// The runs started here, in order, each with its end.
    pub fn started(&self) -> &[Started] {
        &self.read.started
    }

    /// The acts on the seats of runs started here, in order.
    pub fn seated(&self) -> &[Seated] {
        &self.read.seated
    }

    pub fn torn(&self) -> usize {
        self.torn
    }

    /// The seq the next act gets, or why there is none.
    pub fn next(&self) -> Result<u64, String> {
        match self.broken {
            false => Ok(self.read.entries),
            true => Err(at(
                "an entry could not be written before",
                "no act is taken",
            )),
        }
    }

    /// Whether `run` can still be added: neither its folder nor its record
    /// is there already.
    pub fn is_new(&self, folder: &str, head: &Digest) -> Result<(), String> {
        match self.read.taken(folder, head) {
            None => Ok(()),
            Some(run) => Err(at(
                "this run, or another in its folder, was added before",
                format!("run={}", Digest(run.0)),
            )),
        }
    }

    /// Adds a run and syncs it.
    pub fn add(&mut self, new: NewRun) -> Result<Added, String> {
        self.is_new(&new.folder, &new.head)?;
        if !plain_principal(&new.name) || !plain_folder(&new.folder) {
            return Err(at("a name the log does not take", "field=name or folder"));
        }
        let seq = self.next()?;
        let act = Added {
            seq,
            run: run_id(seq, &new.principal, &new.plan, &new.head),
            principal: new.principal,
            name: new.name,
            head: new.head,
            plan: new.plan,
            folder: new.folder,
        };
        self.append(Act::Added(act.clone()))?;
        Ok(act)
    }

    /// Writes down that a run is started, and syncs it: before there is
    /// anything of the run.
    pub fn start(&mut self, new: NewStart) -> Result<Started, String> {
        if !plain_principal(&new.name) {
            return Err(at("a name the log does not take", "field=name"));
        }
        let seq = self.next()?;
        let act = started(seq, start_id(seq, &new), new);
        self.append(Act::Started(act.clone()))?;
        Ok(act)
    }

    /// Writes down how a started run ended, and syncs it.
    pub fn end(&mut self, run: &Started, how: How) -> Result<Started, String> {
        self.append(Act::Ended(Ended {
            seq: self.next()?,
            principal: run.principal,
            name: run.name.clone(),
            run: run.run,
            how,
        }))?;
        Ok(Started {
            ended: Some(how),
            ..run.clone()
        })
    }

    /// Writes down that a run of the root was replayed, and syncs it. Its seq
    /// is the caller's, from [`Acts::next`], because the answer whose digest
    /// it holds says it too.
    pub fn replayed(&mut self, act: Replayed) -> Result<(), String> {
        if act.seq != self.next()? {
            return Err(at("a replay out of its place", format!("seq={}", act.seq)));
        }
        self.append(Act::Replayed(act))
    }

    /// Writes down that a principal acts on the seat of `run`, and syncs it:
    /// before the act is in the seat's queue. Returns the entry's seq.
    pub fn seat(
        &mut self,
        (principal, name): (Digest, String),
        run: RunId,
        number: u32,
        act: Digest,
    ) -> Result<u64, String> {
        let seq = self.next()?;
        self.append(Act::Seated(Seated {
            seq,
            principal,
            name,
            run,
            number,
            act,
        }))?;
        Ok(seq)
    }

    /// Takes the log's writer away, so that the next append fails.
    #[cfg(test)]
    pub(crate) fn unwritable(&mut self, path: &Path) {
        self.file = File::open(path).unwrap();
    }

    fn append(&mut self, act: Act) -> Result<(), String> {
        let seq = self.next()?;
        self.read
            .fits(&act)
            .map_err(|why| at(why, format!("entry={seq}")))?;
        let body = encode(&act, &self.read.head);
        let digest = sha(&[DOMAIN, &body]);
        let frame = [&(body.len() as u32).to_le_bytes()[..], &body, &digest].concat();
        self.broken = true;
        self.file
            .write_all(&frame)
            .and_then(|()| self.file.sync_all())
            .map_err(|e| at("cannot write the entry", e))?;
        self.broken = false;
        self.read.take(act);
        self.read.head = digest;
        self.read.whole += frame.len();
        Ok(())
    }
}

/// A program that is being started holds a copy of every open file until it is
/// the program: the lock ends here, not with the last copy.
impl Drop for Acts {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn log(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("om-ares-acts-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d.join("edge.log")
    }

    fn new(n: u8) -> NewRun {
        NewRun {
            principal: Digest([9; 32]),
            name: "ann".into(),
            head: Digest([n; 32]),
            plan: Digest([7; 32]),
            folder: format!("run-{n}"),
        }
    }

    fn replay(seq: u64, run: RunId) -> Replayed {
        Replayed {
            seq,
            principal: Digest([8; 32]),
            name: "olga".into(),
            run,
            verdict: LegVerdict::NotRun,
            answer: Digest([5; 32]),
        }
    }

    /// A run added, replayed, and another added.
    fn three(tag: &str) -> (PathBuf, [Added; 2], Replayed) {
        let p = log(tag);
        let mut acts = Acts::open(&p).unwrap();
        let first = acts.add(new(1)).unwrap();
        let again = replay(acts.next().unwrap(), first.run);
        acts.replayed(again.clone()).unwrap();
        // The third by another process.
        drop(acts);
        let last = Acts::open(&p).unwrap().add(new(2)).unwrap();
        (p, [first, last], again)
    }

    #[test]
    fn what_was_done_is_read_back_and_a_run_is_added_once() {
        let (p, all, again) = three("back");
        let mut acts = Acts::open(&p).unwrap();
        assert_eq!(acts.added(), all);
        assert_eq!(acts.replays(), [again]);
        assert_eq!((all[0].seq, all[1].seq), (0, 2));
        assert_ne!(all[0].run, all[1].run);
        let same_head = NewRun {
            folder: "other".into(),
            ..new(1)
        };
        let same_folder = NewRun {
            head: Digest([3; 32]),
            ..new(1)
        };
        for again in [same_head, same_folder] {
            let e = acts.add(again).unwrap_err();
            assert!(e.contains("added before"), "{e}");
        }
        // A replay of no run here, and one at another place than the next.
        assert!(acts.replayed(replay(3, RunId([0; 32]))).is_err());
        assert!(acts.replayed(replay(2, all[0].run)).is_err());
        acts.replayed(replay(3, all[0].run)).unwrap();
        // After a write that failed nothing is added.
        acts.unwritable(&p);
        assert!(acts.replayed(replay(4, all[0].run)).is_err());
        assert!(acts.next().unwrap_err().contains("no act is taken"));
        assert!(acts.add(new(3)).unwrap_err().contains("no act is taken"));
        drop(acts);
        assert_eq!(Acts::open(&p).unwrap().next(), Ok(4));
        let none = Acts::open(&log("none")).unwrap();
        assert_eq!((none.added().len(), none.torn()), (0, 0));
    }

    /// Every bit of the file is under a digest, a length, or the header.
    #[test]
    fn a_changed_bit_is_refused_or_shows_fewer_acts() {
        let (p, all, _) = three("bits");
        let whole = std::fs::read(&p).unwrap();
        for at in 0..whole.len() {
            for bit in 0..8 {
                let mut bad = whole.clone();
                bad[at] ^= 1 << bit;
                if let Ok(r) = verify(&bad) {
                    assert!(
                        r.entries < 3 && r.added == all[..r.added.len()],
                        "{at}.{bit}"
                    );
                    assert!(r.whole < bad.len(), "{at}.{bit}: nothing says it was cut");
                }
            }
        }
        // The first entry taken out, two exchanged, one twice.
        let end = |from: usize| {
            let len = whole[from..].first_chunk::<4>().unwrap();
            from + 4 + u32::from_le_bytes(*len) as usize + 32
        };
        let (one, two) = (end(HEADER), end(end(HEADER)));
        let (h, a, b, c) = (
            &whole[..HEADER],
            &whole[HEADER..one],
            &whole[one..two],
            &whole[two..],
        );
        for bad in [[h, b, c].concat(), [h, b, a].concat(), [h, a, a].concat()] {
            assert!(verify(&bad).is_err());
        }
    }

    /// An entry whose digests are all right and whose words no writer gives.
    #[test]
    fn a_forged_entry_is_refused_by_what_it_says() {
        let p = log("forged");
        let act = Acts::open(&p).unwrap().add(new(1)).unwrap();
        let genesis = sha(&[&header()]);
        type Bend = fn(&mut Added);
        let bends: [(Bend, &str); 5] = [
            (|a| a.folder = "../x".into(), "no writer gives"),
            (|a| a.folder = ".edge".into(), "no writer gives"),
            (|a| a.name = String::new(), "no writer gives"),
            (|a| a.run = RunId([0; 32]), "the run's id"),
            (|a| a.seq = 1, "seq"),
        ];
        for (bend, words) in bends {
            let mut bad = act.clone();
            bend(&mut bad);
            let e = decode(&encode(&Act::Added(bad), &genesis), 0, &genesis).unwrap_err();
            assert!(e.contains(words), "{e}");
        }
        for good in [Act::Added(act.clone()), Act::Replayed(replay(0, act.run))] {
            let mut kind = encode(&good, &genesis);
            assert_eq!(decode(&kind, 0, &genesis).unwrap(), good);
            assert!(decode(&[&kind[..], &[0]].concat(), 0, &genesis).is_err());
            for other in [0, 6] {
                kind[40] = other;
                assert_eq!(decode(&kind, 0, &genesis), Err("an unknown kind"));
            }
        }
        // A whole log whose one entry replays a run nobody added.
        let body = encode(&Act::Replayed(replay(0, act.run)), &genesis);
        let len = (body.len() as u32).to_le_bytes();
        let log = [&header(), &len[..], &body, &sha(&[DOMAIN, &body])].concat();
        assert!(verify(&log).unwrap_err().contains("not whole before it"));
        let mut verdict = body;
        let at = verdict.len() - 33;
        verdict[at] = 4;
        assert_eq!(decode(&verdict, 0, &genesis), Err("an unknown verdict"));
    }

    #[test]
    fn an_act_on_a_seat_stands_only_under_a_run_under_way_and_in_its_place() {
        let p = log("seat");
        let mut acts = Acts::open(&p).unwrap();
        let who = || (Digest([8; 32]), "olga".to_string());
        let run = acts
            .start(NewStart {
                principal: Digest([9; 32]),
                name: "ann".into(),
                library: Digest([1; 32]),
                request: Digest([2; 32]),
                program: Digest([3; 32]),
            })
            .unwrap();
        let put = |acts: &mut Acts, run, n: u32| acts.seat(who(), run, n, Digest([n as u8; 32]));
        assert!(put(&mut acts, run.run, 0).is_err());
        assert!(put(&mut acts, run.run, 2).is_err());
        assert!(put(&mut acts, RunId([0; 32]), 1).is_err());
        assert_eq!(put(&mut acts, run.run, 1), Ok(1));
        // The first could not be put in the queue: another of its number.
        assert_eq!(put(&mut acts, run.run, 1), Ok(2));
        for n in 2..=MAX_SEAT_ACTS {
            put(&mut acts, run.run, n).unwrap();
        }
        assert!(put(&mut acts, run.run, MAX_SEAT_ACTS + 1).is_err());
        assert!(put(&mut acts, run.run, 1).is_err());
        // Each run counts its own.
        let other = acts.start(start(5)).unwrap();
        assert!(put(&mut acts, other.run, 2).is_err());
        put(&mut acts, other.run, 1).unwrap();
        put(&mut acts, run.run, MAX_SEAT_ACTS).unwrap();
        acts.end(&run, How::NotClosed).unwrap();
        let late = put(&mut acts, run.run, MAX_SEAT_ACTS).unwrap_err();
        assert!(late.contains("not under way"), "{late}");
        let was = acts.seated().to_vec();
        drop(acts);
        let again = Acts::open(&p).unwrap();
        assert_eq!(again.seated(), was);
        assert_eq!(was.len(), MAX_SEAT_ACTS as usize + 3);
        let first = Seated {
            seq: 1,
            principal: Digest([8; 32]),
            name: "olga".into(),
            run: run.run,
            number: 1,
            act: Digest([1; 32]),
        };
        assert_eq!(was[0], first);
    }

    #[test]
    fn an_entry_cut_short_is_cut_off_and_counted() {
        let (p, all, _) = three("torn");
        let whole = std::fs::read(&p).unwrap();
        std::fs::write(&p, &whole[..whole.len() - 1]).unwrap();
        let mut open = Acts::open(&p).unwrap();
        assert_eq!(open.added(), &all[..1]);
        assert!(open.torn() > 0);
        assert_eq!(open.add(new(2)).unwrap(), all[1]);
        assert_eq!(std::fs::read(&p).unwrap(), whole);
    }

    #[test]
    fn one_holds_the_log_and_a_link_is_not_followed() {
        let (p, _, _) = three("lock");
        let serving = Acts::open(&p).unwrap();
        assert!(Acts::open(&p).unwrap_err().contains("another om-ares"));
        // What a program that is being started holds for a moment.
        let _copy = serving.file.try_clone().unwrap();
        drop(serving);
        Acts::open(&p).unwrap();
        #[cfg(unix)]
        {
            let link = p.with_file_name("link.log");
            std::os::unix::fs::symlink(&p, &link).unwrap();
            assert!(Acts::open(&link).is_err());
        }
    }

    fn start(n: u8) -> NewStart {
        NewStart {
            principal: Digest([9; 32]),
            name: "ann".into(),
            library: Digest([n; 32]),
            request: Digest([2; 32]),
            program: Digest([3; 32]),
        }
    }

    const WHOLE: How = How::Closed {
        head: Digest([1; 32]),
        plan: Digest([7; 32]),
    };

    #[test]
    fn a_started_run_ends_once_and_is_like_an_added_one_when_it_is_whole() {
        let p = log("started");
        let mut acts = Acts::open(&p).unwrap();
        let all: Vec<_> = (0..6).map(|_| acts.start(start(4)).unwrap()).collect();
        // The same asked for twice is two runs.
        assert_ne!(all[0].run, all[1].run);
        assert!(acts.replayed(replay(6, all[0].run)).is_err());
        let hows = [WHOLE, HOWS[0].1, HOWS[1].1, HOWS[2].1, HOWS[3].1];
        let done: Vec<_> = all
            .iter()
            .zip(hows)
            .map(|(s, how)| acts.end(s, how).unwrap())
            .collect();
        for (s, how) in all.iter().zip(hows).chain([(&done[0], How::Wall)]) {
            assert!(acts.end(s, how).unwrap_err().contains("a second end"));
        }
        let other = Started {
            name: "bob".into(),
            ..all[5].clone()
        };
        assert!(acts.end(&other, WHOLE).unwrap_err().contains("another"));
        let none = Started {
            run: RunId([0; 32]),
            ..all[5].clone()
        };
        assert!(acts.end(&none, WHOLE).unwrap_err().contains("not started"));
        // What was refused left nothing, and all of it is read back.
        drop(acts);
        let mut acts = Acts::open(&p).unwrap();
        assert_eq!(acts.next(), Ok(11));
        assert_eq!(acts.started(), [&done[..], &all[5..]].concat());
        let whole = done[0].added().unwrap();
        assert_eq!((whole.run, whole.folder), (all[0].run, all[0].folder()));
        assert!(done[1..].iter().all(|s| s.added().is_none()));
        acts.replayed(replay(11, all[0].run)).unwrap();
        assert!(acts.replayed(replay(12, all[1].run)).is_err());
        // Neither its record nor the folder of any started run is added.
        assert!(acts.add(new(1)).unwrap_err().contains("added before"));
        let there = NewRun {
            folder: all[5].folder(),
            ..new(8)
        };
        assert!(acts.add(there).unwrap_err().contains("added before"));
        acts.add(new(2)).unwrap();
    }

    #[test]
    fn a_forged_start_or_end_is_refused_by_what_it_says() {
        let p = log("forged-start");
        let act = Acts::open(&p).unwrap().start(start(4)).unwrap();
        let genesis = sha(&[&header()]);
        type Bend = fn(&mut Started);
        let bends: [Bend; 6] = [
            |s| s.principal = Digest([0; 32]),
            |s| s.library = Digest([0; 32]),
            |s| s.request = Digest([0; 32]),
            |s| s.program = Digest([0; 32]),
            |s| s.run = RunId([0; 32]),
            |s| s.name = "Ann".into(),
        ];
        for bend in bends {
            let mut bad = act.clone();
            bend(&mut bad);
            assert!(decode(&encode(&Act::Started(bad), &genesis), 0, &genesis).is_err());
        }
        let end = |how| {
            Act::Ended(Ended {
                seq: 0,
                principal: act.principal,
                name: act.name.clone(),
                run: act.run,
                how,
            })
        };
        let hows = HOWS.map(|h| h.1);
        for good in [Act::Started(act.clone()), end(WHOLE)]
            .into_iter()
            .chain(hows.map(end))
        {
            let body = encode(&good, &genesis);
            assert_eq!(decode(&body, 0, &genesis).unwrap(), good);
            assert!(decode(&[&body[..], &[0]].concat(), 0, &genesis).is_err());
            assert!(decode(&body[..body.len() - 1], 0, &genesis).is_err());
        }
        let mut body = encode(&end(How::Wall), &genesis);
        for byte in [0, 6] {
            *body.last_mut().unwrap() = byte;
            assert_eq!(decode(&body, 0, &genesis), Err("an unknown end"));
        }
    }

    /// A body is 107 bytes at least and 712 at most, which is worked out from
    /// its fields: one length on each side is refused, and at each bound a
    /// frame that is not all there is only one cut short.
    #[test]
    fn an_entry_has_a_length_between_two_bounds() {
        let framed = |len: u32| [header(), len.to_le_bytes().to_vec()].concat();
        for len in [107, 712] {
            assert_eq!(verify(&framed(len)).unwrap().entries, 0, "{len}");
        }
        for len in [106, 713] {
            let e = verify(&framed(len)).unwrap_err();
            assert!(e.contains("of a length none has"), "{len}: {e}");
        }
    }

    /// Either name alone that the log does not take refuses a run, and a log
    /// that is whole is not written at all when it is opened.
    #[test]
    fn each_name_is_checked_and_a_whole_log_is_not_written() {
        let p = log("names");
        let mut acts = Acts::open(&p).unwrap();
        let person = NewRun {
            name: "a b".into(),
            ..new(1)
        };
        let folder = NewRun {
            folder: "a/b".into(),
            ..new(1)
        };
        for bad in [person, folder] {
            assert!(acts.add(bad).unwrap_err().contains("does not take"));
        }
        drop(acts);
        let then = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1);
        let file = std::fs::OpenOptions::new().append(true).open(&p).unwrap();
        file.set_modified(then).unwrap();
        Acts::open(&p).unwrap();
        assert_eq!(std::fs::metadata(&p).unwrap().modified().unwrap(), then);
    }
}
