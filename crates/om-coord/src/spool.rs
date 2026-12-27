//! The spool bus: the two-way bus and the tap between `om-loop` processes
//! (card section 3.4, "a spool directory for om-loop processes").
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-3, from
//! evidence/review/coord-r22.txt (sections 3.4 and 5). No source file is
//! carried.
//!
//! # Layout
//!
//! A spool is a directory with one directory per agent, and in each two
//! queues and a tap:
//!
//! ```text
//! ROOT/AGENT/up/    the agent's messages to the coordinator (proposal, done)
//! ROOT/AGENT/down/  the coordinator's messages to the agent (nudge, order,
//!                   answer, cancel)
//! ROOT/AGENT/tap.log  the agent's sealed chain entries, one tap frame each
//!                   (`coordinator::tap_frame`: body_len:u32 body digest:32),
//!                   one after another, no header
//! ROOT/.seat/in/    the seat's acts, when the seat is on
//! ```
//!
//! Each has one writer: the agent writes `up/` and `tap.log`, the
//! coordinator `down/`, the edge the seat's. Every message is one file named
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
//! `Queue::refill`), and bytes whose SHA-256 is not the name's.
//!
//! Every file is opened without following a link and without waiting, and
//! must be a regular file no longer than the longest its queue can hold
//! ([`MAX_MESSAGE_BYTES`], [`MAX_SEAT_ACT_BYTES`]); a pipe, a folder, a link
//! or a longer file is refused by name. What is in order before a fault of
//! any of these kinds is taken, and the next reading meets the fault.
//!
//! What a look costs the coordinator: it takes at most
//! [`super::coordinator::LOOK_MESSAGES`] messages of an agent and keeps the
//! other names it saw for the next look, so a file is listed once and not
//! once a look. When none is left it asks for the folder's times, and lists
//! only if they changed; as a file system's clock may be coarse, times are
//! trusted once a listing began [`SETTLED`] after they were first seen. A
//! folder that keeps changing is listed again at every look, which takes
//! about 40 ms at the most names. One of more than [`MAX_QUEUE_NAMES`] names
//! is refused.
//!
//! An error of the coordinator's own process or machine (no descriptor left,
//! a full or failing disk, no memory) says nothing of the agent: it is told
//! apart ([`Fault`]), takes nothing, and the next look asks again.
//!
//! # The tap
//!
//! The endpoint makes `tap.log` with its first entry, for its owner alone,
//! then appends each frame with one write and syncs it. After an append that
//! failed it takes no other: what follows half a frame could not be read.
//! The coordinator keeps the file open (one descriptor for each agent) and
//! its place in it, so a look that finds nothing asks for the file's length
//! and no more. An unfinished last
//! frame is not there yet. A length past `MAX_ENTRY_BYTES`, a wrong digest
//! and a file shorter than what was read are refused, naming the file and
//! the offset. One look stops after [`super::coordinator::LOOK_FRAMES`] frames
//! or the frame that brings it to [`super::coordinator::LOOK_BYTES`]; the next
//! goes on from there.
//!
//! Until 2026-12-25 a tap was a queue like the others, `ROOT/AGENT/tap/`,
//! one file an entry. It is not written any more; [`read_tap`] and
//! [`SpoolCoordinator::reopen`] still read it, where no `tap.log` stands.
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
//! The folder lies in the agent's reach. One that is gone, that is not the
//! folder the side was opened with (a link to another agent's is not), or
//! that cannot be written into is that agent's loss alone
//! ([`Delivery::Undeliverable`]). A limit: the folder is checked by its path
//! and written by its path. An agent that puts a link in its place between
//! the two, some microseconds, has one message of its own written where the
//! link leads.
//!
//! # The wait
//!
//! [`SpoolEndpoint`]'s `wait` polls `down/` and, while nothing has come and
//! the time asked is not spent, sleeps in steps of at most
//! [`WAIT_STEP_MILLIS`]. The loop never sleeps itself; its port may, and
//! this one does: the coordinator is another process.

use super::coordinator::{
    tap_frame, CoordinatorBus, Delivery, Fault, LOOK_BYTES, LOOK_FRAMES, LOOK_MESSAGES,
};
use super::line::Place;
use super::log::CoordLog;
use super::seat::SEAT_ACT_MAGIC;
use om_harness::agent::ports::BusPort;
use om_harness::agent::{LoopLog, LoopReceipt, LOOP_LOG_MAGIC, LOOP_LOG_VERSION, MAX_ENTRY_BYTES};
use om_harness::digest::sha256;
use om_harness::ir::harness_loop::bus::{
    BusMessage, BUS_MAGIC, MAX_BUS_TEXT_BYTES, MAX_FAILED_CALLS, MAX_PROPOSAL_LIST,
};
use om_harness::open_to_read;
use om_ir::digest::{unhex, Digest32};
use om_ir::OmError;
use std::collections::BTreeMap;
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// The longest sleep of one step of a wait.
pub const WAIT_STEP_MILLIS: u64 = 10;
/// The digits of a file's place in its queue.
pub const SEQ_DIGITS: usize = 10;
/// The longest message of an up or a down queue, 55,964 bytes: the encoding
/// (`om_harness::ir::harness_loop::bus`) of a proposal with every list and
/// text at its own bound.
pub const MAX_MESSAGE_BYTES: usize = (BUS_MAGIC.len() + 2 + (4 + 64) + 32 + 4 + 1)
    + (32 + 4 + (1 + 32))
    + (4 + MAX_PROPOSAL_LIST * (4 + 32))
    + 2 * (4 + MAX_PROPOSAL_LIST * 32)
    + (4 + MAX_FAILED_CALLS * 8)
    + 2 * (4 + MAX_BUS_TEXT_BYTES)
    + 2 * (1 + 32)
    + (1 + 1 + 4 + MAX_BUS_TEXT_BYTES);
/// The longest act of the seat queue, 16,541 bytes: an answer that amends
/// with the longest text ([`super::seat::SeatAct::encode`]).
pub const MAX_SEAT_ACT_BYTES: usize =
    (SEAT_ACT_MAGIC.len() + 2 + 32 + 4 + (4 + 64)) + (1 + 32 + 1 + 4 + MAX_BUS_TEXT_BYTES);
/// A tap frame's length field and digest.
const FRAME_REST: usize = 4 + 32;
/// The most names, temporary ones too, a queue's folder may hold. An agent
/// that proposes as often as the loop lets it writes about ten.
pub const MAX_QUEUE_NAMES: usize = 65_536;
/// How long a folder's times must have stood before a listing that finds
/// nothing new under them is the last one: the coarsest clock of a file
/// system in use counts in steps of 2 s.
pub const SETTLED: Duration = Duration::from_secs(2);
/// Below this place a write lists its queue each time, which is cheap.
const SHORT_QUEUE: u64 = 256;
/// What is read of a tap at once.
const PIECE: u64 = 64 * 1024;
/// The prefix of a file being written.
const TMP: &str = ".tmp-";

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.coord.spool: {what} ({detail})"))
}

/// The errors that say what this process or its machine lacks, and nothing of
/// the file asked for: `EIO`, `ENOMEM`, `ENFILE`, `EMFILE`, `ENOSPC` (the
/// numbers of Linux and macOS) and `EDQUOT` (Linux's).
const OWN_ERRORS: [i32; 6] = [5, 12, 23, 24, 28, 122];

/// [`refuse`] for an error of the system, as whose fault it is.
fn failed(what: &str, at: &Path, e: std::io::Error) -> Fault {
    let said = refuse(what, format!("file={}, cause={e}", at.display()));
    match e.raw_os_error() {
        Some(n) if OWN_ERRORS.contains(&n) => Fault::Ours(said),
        _ => Fault::Theirs(said),
    }
}

fn name(agent: &[u8]) -> String {
    String::from_utf8_lossy(agent).into_owned()
}

/// The one rule for an agent's name, which is a folder's name too.
pub(crate) fn valid_agent(agent: &[u8]) -> bool {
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

/// One queue: its directory, the place of the next file to take or write,
/// from 1, and the most bytes a file of it holds.
#[derive(Debug)]
struct Queue {
    dir: PathBuf,
    next: u64,
    largest: usize,
    /// The most names its folder may hold.
    names: usize,
    /// The files a listing gave that are not taken yet, from `next` on.
    found: Listed,
    /// The folder's times when it was last listed.
    times: Option<Times>,
    /// No file named from now on is looked at ([`Queue::seal`]).
    sealed: bool,
    /// What the last listing found wrong. It is met once `found` is empty.
    fault: Option<OmError>,
    /// The folder's times after the last write at a place, and that place.
    written: Option<(Stamp, u64)>,
    /// The folder's device and number, when it must stay the same one.
    home: Option<(u64, u64)>,
}

/// A folder's device, number and time of change: a file named in it or
/// taken out of it changes the last.
type Stamp = (u64, u64, i64, i64);

#[derive(Debug)]
struct Times {
    stamp: Stamp,
    since: Instant,
    /// The listing under them began when they had stood for [`SETTLED`].
    settled: bool,
}

/// The files of a queue by place, each with the digest its name holds.
type Listed = BTreeMap<u64, (Digest32, PathBuf)>;

impl Queue {
    /// Creates the directory if missing; it must hold no file.
    fn open_empty(dir: PathBuf, largest: usize, whose: &str) -> Result<Queue, OmError> {
        fs::create_dir_all(&dir).map_err(|e| {
            refuse(
                "cannot create a spool queue",
                format!("{}: {e}", dir.display()),
            )
        })?;
        if holds_files(&dir)? {
            return Err(refuse(
                "a spool queue already holds files: it belongs to another run; use an empty spool",
                format!("{whose}, dir={}", dir.display()),
            ));
        }
        Ok(Queue::reader(dir, largest))
    }

    /// A queue read from its first file, with no check that it is empty.
    fn reader(dir: PathBuf, largest: usize) -> Queue {
        Queue::from_place(dir, 1, largest)
    }

    fn from_place(dir: PathBuf, next: u64, largest: usize) -> Queue {
        Queue {
            dir,
            next,
            largest,
            names: MAX_QUEUE_NAMES,
            found: Listed::new(),
            times: None,
            sealed: false,
            fault: None,
            written: None,
            home: None,
        }
    }

    /// From now on nothing is written but into the folder that is here now,
    /// which must be a real one in a real one. Otherwise every write is
    /// refused.
    fn keep_home(&mut self) -> Result<(), Fault> {
        let real = |p: &Path| standing(p).map(|m| m.filter(|m| m.is_dir()));
        let above = self.dir.parent().map(real).transpose()?.flatten();
        let own = above.and(real(&self.dir)?);
        // No folder has the number 0.
        self.home = Some(own.map_or((0, 0), |m| (m.dev(), m.ino())));
        Ok(())
    }

    fn stamp(&self) -> Result<Stamp, Fault> {
        let m = fs::metadata(&self.dir).map_err(|e| self.unlisted(e))?;
        // A file may be given the number the folder had.
        let ino = if m.is_dir() { m.ino() } else { 0 };
        Ok((m.dev(), ino, m.ctime(), m.ctime_nsec()))
    }

    fn unlisted(&self, e: std::io::Error) -> Fault {
        failed("cannot list a spool queue", &self.dir, e)
    }

    /// The names in the folder, [`MAX_QUEUE_NAMES`] at most.
    fn entries(&self) -> Result<impl Iterator<Item = Result<fs::DirEntry, Fault>> + '_, Fault> {
        let listing = fs::read_dir(&self.dir).map_err(|e| self.unlisted(e))?;
        Ok(listing.enumerate().map(|(n, entry)| {
            if n >= self.names {
                return Err(refuse(
                    "a spool queue's folder holds more names than any run gives it",
                    format!("dir={}, max={}", self.dir.display(), self.names),
                )
                .into());
            }
            entry.map_err(|e| self.unlisted(e))
        }))
    }

    /// The bytes of the queue's file at `path`, which must have `digest`.
    fn read_file(&self, path: &Path, digest: &Digest32) -> Result<Vec<u8>, Fault> {
        let largest = self.largest as u64;
        let mut bytes = Vec::new();
        // A file that grows meanwhile is cut here, and its digest is wrong.
        open_to_read(path, largest)
            .and_then(|f| f.take(largest).read_to_end(&mut bytes))
            .map_err(|e| failed("cannot read a spool file", path, e))?;
        let computed = sha256(&bytes);
        if computed != *digest {
            return Err(refuse(
                "a spool file's bytes are not the digest its name holds",
                format!("file={}, computed={computed}", path.display()),
            )
            .into());
        }
        Ok(bytes)
    }

    fn write(&mut self, bytes: &[u8]) -> Result<Digest32, OmError> {
        let digest = self.write_file(self.next, bytes)?;
        self.next += 1;
        Ok(digest)
    }

    /// Writes `bytes` at place `seq` (module text, "Delivery down is by
    /// place"). The queue's own reading place is not moved.
    fn write_at(&mut self, seq: u64, bytes: &[u8]) -> Result<Delivery, Fault> {
        let digest = sha256(bytes);
        let now = self.stamp()?;
        if self.home.is_some_and(|home| home != (now.0, now.1)) {
            return Err(refuse(
                "a spool queue's folder is not the one it was",
                format!("dir={}", self.dir.display()),
            )
            .into());
        }
        // A long queue in which nothing changed since this writer's last
        // write is not listed again. What another put there within the same
        // tick of the clock is not seen, and spoils its own reader's queue
        // alone: a link never replaces a file.
        let after_own = seq > SHORT_QUEUE && self.written == Some((now, seq - 1));
        let mut held_before = seq == 1 || after_own;
        let listing = (!after_own).then(|| self.entries()).transpose()?;
        for entry in listing.into_iter().flatten() {
            let entry = entry?;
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
                )
                .into());
            }
            self.read_file(&entry.path(), &digest)?;
            return Ok(Delivery::AlreadyThere);
        }
        if !held_before {
            return Err(refuse(
                "a message for a place past the next of its queue",
                format!("dir={}, seq={seq}", self.dir.display()),
            )
            .into());
        }
        let tmp = self.dir.join(format!("{TMP}{}", file_name(seq, &digest)));
        match fs::remove_file(&tmp) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                let what = "cannot remove a temporary spool file a dead writer left";
                return Err(failed(what, &tmp, e));
            }
        }
        self.write_file(seq, bytes)?;
        self.written = Some((self.stamp()?, seq));
        Ok(Delivery::Written)
    }

    fn write_file(&mut self, seq: u64, bytes: &[u8]) -> Result<Digest32, Fault> {
        if bytes.len() > self.largest {
            return Err(refuse(
                "a message is longer than any its queue can hold",
                format!(
                    "dir={}, seq={seq}, len={}, max={}",
                    self.dir.display(),
                    bytes.len(),
                    self.largest
                ),
            )
            .into());
        }
        let digest = sha256(bytes);
        let final_name = file_name(seq, &digest);
        let target = self.dir.join(&final_name);
        let tmp = self.dir.join(format!("{TMP}{final_name}"));
        let fault = |what: &str, e: std::io::Error| failed(what, &target, e);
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

    /// Removes the `.tmp-` files of this queue (its writer died). One that
    /// cannot be removed is named by the write that finds it in its way.
    fn remove_stale(&self) -> u32 {
        let removed = |entry: &fs::DirEntry| {
            entry.file_name().to_string_lossy().starts_with(TMP)
                && fs::remove_file(entry.path()).is_ok()
        };
        let listing = fs::read_dir(&self.dir).into_iter().flatten().flatten();
        listing.filter(removed).count() as u32
    }

    /// The whole files from the next place on, in order, each checked. What
    /// is good before a fault is handed over, and the next reading meets it.
    fn read_new(&mut self) -> Result<Vec<Vec<u8>>, Fault> {
        self.read_some(usize::MAX)
    }

    /// At most `most` of them; the rest are left for the next reading.
    fn read_some(&mut self, most: usize) -> Result<Vec<Vec<u8>>, Fault> {
        if self.found.is_empty() && !self.sealed && !self.unchanged()? {
            self.refill(Queue::list)?;
        }
        self.take_found(most)
    }

    /// The next `most` of them, or all: refused where a fault comes before.
    fn read_all(&mut self, most: u64) -> Result<Vec<Vec<u8>>, Fault> {
        let mut all = Vec::new();
        while (all.len() as u64) < most {
            let left = usize::try_from(most - all.len() as u64).unwrap_or(usize::MAX);
            match self.read_some(left)? {
                more if more.is_empty() => break,
                more => all.extend(more),
            }
        }
        Ok(all)
    }

    /// The bytes of all that lies in the folder but the files before the next
    /// place, whatever it is. Of a folder that cannot be listed, its own.
    fn behind(&self) -> Result<u64, Fault> {
        let len = |path: &Path| Ok(standing(path)?.map_or(0, |m| m.len()));
        let listing = match self.entries() {
            Err(Fault::Theirs(_)) => return len(&self.dir),
            listing => listing?,
        };
        let mut bytes = 0;
        for entry in listing {
            let entry = entry?;
            let place = entry.file_name().to_str().and_then(parse_name);
            if place.is_none_or(|(seq, _)| seq == 0 || seq >= self.next) {
                bytes += len(&entry.path())?;
            }
        }
        Ok(bytes)
    }

    /// Whether nothing was named here since a listing that can be trusted.
    /// When not, a listing must follow.
    fn unchanged(&mut self) -> Result<bool, Fault> {
        let stamp = self.stamp()?;
        match &mut self.times {
            Some(t) if t.stamp == stamp => {
                if t.settled {
                    return Ok(true);
                }
                t.settled = t.since.elapsed() >= SETTLED;
            }
            other => {
                *other = Some(Times {
                    stamp,
                    since: Instant::now(),
                    settled: false,
                });
            }
        }
        Ok(false)
    }

    /// Lists the folder a last time: what is named after it is not looked at.
    fn seal(&mut self) -> Result<(), Fault> {
        if !self.sealed {
            match self.refill(Queue::list) {
                Err(Fault::Theirs(e)) => self.fault = Some(e),
                done => done?,
            }
            self.sealed = true;
        }
        Ok(())
    }

    /// The files from the next place on, by place, as one listing gives them,
    /// and the first thing wrong with a name. Of two files for one place
    /// neither is given.
    fn list(&self) -> Result<(Listed, Option<OmError>), Fault> {
        let (mut found, mut fault, mut twice) = (Listed::new(), None, Vec::new());
        for entry in self.entries()? {
            let path = entry?.path();
            let text = path.file_name().and_then(|f| f.to_str()).unwrap_or("");
            if text.starts_with(TMP) {
                continue;
            }
            let Some((seq, digest)) = parse_name(text).filter(|(seq, _)| *seq >= 1) else {
                fault.get_or_insert_with(|| refuse(
                    "a spool file is not named SEQ-DIGEST (10 digits from 0000000001, a dash, 64 lowercase hex digits)",
                    format!("file={}", path.display()),
                ));
                continue;
            };
            if seq < self.next {
                continue;
            }
            if let Some((_, other)) = found.insert(seq, (digest, path.clone())) {
                fault = Some(refuse(
                    "two spool files hold one place in their queue",
                    format!("files={} and {}", other.display(), path.display()),
                ));
                twice.push(seq);
            }
        }
        twice.iter().for_each(|seq| drop(found.remove(seq)));
        Ok((found, fault))
    }

    /// A listing is not one moment. A long folder is read in several parts,
    /// and a file named meanwhile is in it or not (POSIX, `readdir`): place
    /// `n` may be missing where `n + 1`, named after it, is there. A name is
    /// never taken back, so a listing that begins now has every place before
    /// the last one seen. A place missing there too is a gap, and what the
    /// second listing has past that last one is left for the next reading.
    /// The files in order before a fault are found all the same.
    fn refill(
        &mut self,
        mut list: impl FnMut(&Queue) -> Result<(Listed, Option<OmError>), Fault>,
    ) -> Result<(), Fault> {
        (self.found, self.fault) = (Listed::new(), None);
        // Trusted again only once this listing was read to its end.
        let times = self.times.take();
        let (mut found, mut fault) = list(self)?;
        if let Some((&last, _)) = found.last_key_value() {
            if found.len() as u64 != last - self.next + 1 {
                (found, fault) = list(self)?;
                found.retain(|seq, _| *seq <= last);
            }
        }
        let gap = (self.next..).zip(found.keys()).find(|(n, seq)| n != *seq);
        if let Some((next, _)) = gap {
            let past = found.split_off(&next);
            fault = fault.or(past.values().next().map(|(_, path)| {
                refuse(
                    "a spool queue has a gap: a file is past the next place while the next is missing",
                    format!("file={}, next={next}", path.display()),
                )
            }));
        }
        (self.found, self.fault, self.times) = (found, fault, times);
        Ok(())
    }

    /// Reads `most` of the files found, or those before one that is refused.
    /// That one is met by the next reading, for which the folder is listed
    /// anew, but for a sealed one.
    fn take_found(&mut self, most: usize) -> Result<Vec<Vec<u8>>, Fault> {
        let mut taken = Vec::new();
        while taken.len() < most {
            let Some((_, (digest, path))) = self.found.first_key_value() else {
                break;
            };
            match self.read_file(path, digest) {
                Ok(bytes) => taken.push(bytes),
                Err(e) => {
                    if !self.sealed {
                        (self.found, self.times) = (Listed::new(), None);
                    }
                    return if taken.is_empty() { Err(e) } else { Ok(taken) };
                }
            }
            self.found.pop_first();
            self.next += 1;
        }
        match &self.fault {
            Some(e) if taken.is_empty() && most > 0 => Err(Fault::Theirs(e.clone())),
            _ => Ok(taken),
        }
    }

    /// One listing by `list` (two if it seems to have a gap), all it gives.
    #[cfg(test)]
    fn read_listed(
        &mut self,
        list: impl FnMut(&Queue) -> Result<(Listed, Option<OmError>), Fault>,
    ) -> Result<Vec<Vec<u8>>, Fault> {
        self.refill(list)?;
        self.take_found(usize::MAX)
    }
}

/// Whether the folder `dir` holds anything.
fn holds_files(dir: &Path) -> Result<bool, Fault> {
    let mut listing = fs::read_dir(dir).map_err(|e| failed("cannot list a spool queue", dir, e))?;
    Ok(listing.next().is_some())
}

/// What stands at `path`, a link not followed: nothing where the system does
/// not show it, unless that is this process's own trouble.
fn standing(path: &Path) -> Result<Option<fs::Metadata>, Fault> {
    match fs::symlink_metadata(path) {
        Ok(m) => Ok(Some(m)),
        Err(e) => match failed("cannot look at a spool file", path, e) {
            Fault::Theirs(_) => Ok(None),
            ours => Err(ours),
        },
    }
}

/// Refuses an agent's folder that holds a tap of either form.
fn no_tap(dir: &Path, whose: &str) -> Result<(), OmError> {
    let (log, folder) = (dir.join(TAP_LOG), dir.join(TAP_DIR));
    for (held, tap) in [
        (standing(&log)?.is_some(), log),
        (
            standing(&folder)?.is_some() && holds_files(&folder)?,
            folder,
        ),
    ] {
        if held {
            return Err(refuse(
                "an agent already has a tap: it belongs to another run; use an empty spool",
                format!("{whose}, tap={}", tap.display()),
            ));
        }
    }
    Ok(())
}

/// The agent's end of its tap.
#[derive(Debug)]
struct TapWriter {
    path: PathBuf,
    file: Option<fs::File>,
    /// The `seq` of the entry it takes next.
    next: u64,
    /// An append began and did not end well.
    broken: bool,
}

impl TapWriter {
    fn new(dir: &Path) -> TapWriter {
        TapWriter {
            path: dir.join(TAP_LOG),
            file: None,
            next: 0,
            broken: false,
        }
    }

    /// Goes on after the entries `there`, which the tap was just read to hold
    /// and to hold no byte more.
    fn go_on(&mut self, there: &[LoopReceipt]) -> Result<(), OmError> {
        let Some(len) = there
            .iter()
            .map(|e| tap_frame(e).len() as u64)
            .reduce(|a, b| a + b)
        else {
            return Ok(());
        };
        let fault = |e: std::io::Error| {
            refuse(
                "cannot go on with an agent's tap",
                format!("file={}, cause={e}", self.path.display()),
            )
        };
        let read = open_to_read(&self.path, len)
            .and_then(|f| f.metadata())
            .map_err(fault)?;
        let file = fs::OpenOptions::new()
            .append(true)
            .open(&self.path)
            .map_err(fault)?;
        let m = file.metadata().map_err(fault)?;
        if (m.dev(), m.ino(), m.len()) != (read.dev(), read.ino(), len) {
            return Err(fault(std::io::Error::other("it is not the file read")));
        }
        (self.file, self.next) = (Some(file), there.len() as u64);
        Ok(())
    }

    fn append(&mut self, frame: &[u8]) -> Result<(), OmError> {
        let at = format!("file={}, seq={}", self.path.display(), self.next);
        let fault = |what: &str, e: std::io::Error| refuse(what, format!("{at}, cause={e}"));
        if self.broken {
            return Err(refuse("an earlier append to this tap failed", at));
        }
        if frame.len() > FRAME_REST + MAX_ENTRY_BYTES {
            return Err(refuse(
                "an entry is longer than a tap frame may hold",
                format!(
                    "{at}, len={}, max={MAX_ENTRY_BYTES}",
                    frame.len() - FRAME_REST
                ),
            ));
        }
        self.broken = true;
        let file = match &mut self.file {
            Some(f) => f,
            none => {
                let f = fs::OpenOptions::new()
                    .append(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&self.path)
                    .map_err(|e| fault("cannot make an agent's tap (has it another writer?)", e))?;
                // The name must be on disk as well as the bytes.
                let dir = self.path.parent().unwrap_or(Path::new("."));
                fs::File::open(dir)
                    .and_then(|d| d.sync_all())
                    .map_err(|e| fault("cannot sync an agent's spool directory", e))?;
                none.insert(f)
            }
        };
        file.write_all(frame)
            .and_then(|()| file.sync_data())
            .map_err(|e| fault("cannot append to an agent's tap", e))?;
        self.broken = false;
        self.next += 1;
        Ok(())
    }
}

/// The reading end of a tap: the file, once it is there, and the place after
/// the last frame taken.
struct TapReader {
    path: PathBuf,
    file: Option<fs::File>,
    at: u64,
    /// The frames before `at`.
    frames: u64,
    /// The first look passes over the frames before this one: they were read
    /// before a crash.
    from: u64,
    /// Nothing is read past the length the file has at the next look, which
    /// is `end`.
    sealed: bool,
    end: Option<u64>,
}

impl TapReader {
    fn new(path: PathBuf) -> TapReader {
        TapReader {
            path,
            file: None,
            at: 0,
            frames: 0,
            from: 0,
            sealed: false,
            end: None,
        }
    }

    /// Hands `take` each whole frame from the reader's place on, its digest
    /// checked, until it answers `false` or no whole frame is left, and
    /// moves the place past each. Returns the bytes left over.
    fn read_on(&mut self, mut take: impl FnMut(&[u8]) -> bool) -> Result<u64, Fault> {
        let fault = |what: &str, detail: String| {
            let at = self.path.display();
            Fault::Theirs(refuse(what, format!("file={at}, {detail}")))
        };
        let io = |e: std::io::Error| failed("cannot read an agent's tap", &self.path, e);
        let file = match &mut self.file {
            Some(f) => f,
            // A tap as a whole has no bound: each of its frames has.
            none => match open_to_read(&self.path, u64::MAX) {
                Ok(f) => none.insert(f),
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    self.end = self.sealed.then_some(0);
                    return Ok(0);
                }
                Err(e) => return Err(io(e)),
            },
        };
        let len = file.metadata().map_err(io)?.len();
        if len < self.at {
            return Err(fault(
                "an agent's tap is shorter than what was read of it",
                format!("len={len}, read={}", self.at),
            ));
        }
        if self.sealed {
            self.end = self.end.or(Some(len));
        }
        let len = len.min(self.end.unwrap_or(len));
        // `held[used..]` are the file's bytes from `self.at` on.
        let (mut held, mut used) = (Vec::new(), 0);
        'read: while self.at < len {
            while let Some((field, rest)) = held[used..].split_first_chunk::<4>() {
                let body_len = u32::from_le_bytes(*field) as usize;
                if body_len > MAX_ENTRY_BYTES {
                    return Err(fault(
                        "a tap frame's length is longer than any entry",
                        format!(
                            "offset={}, frame={}, len={body_len}, max={MAX_ENTRY_BYTES}",
                            self.at, self.frames
                        ),
                    ));
                }
                let Some((body, digest)) = rest
                    .split_at_checked(body_len)
                    .and_then(|(body, rest)| Some((body, rest.first_chunk::<32>()?)))
                else {
                    break;
                };
                let (stored, computed) = (Digest32(*digest), sha256(body));
                if stored != computed {
                    return Err(fault(
                        "a tap frame's digest is not the digest of its body",
                        format!(
                            "offset={}, frame={}, stored={stored}, computed={computed}",
                            self.at, self.frames
                        ),
                    ));
                }
                let end = used + FRAME_REST + body_len;
                let more = take(&held[used..end]);
                (self.at, used) = (self.at + (end - used) as u64, end);
                self.frames += 1;
                if !more {
                    break 'read;
                }
            }
            held.drain(..used);
            used = 0;
            let from = self.at + held.len() as u64;
            let had = held.len();
            held.resize(had + (len - from).min(PIECE) as usize, 0);
            let got = loop {
                match file.read_at(&mut held[had..], from) {
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    got => break got.map_err(io)?,
                }
            };
            held.truncate(had + got);
            if got == 0 {
                break;
            }
        }
        Ok(len - self.at)
    }

    /// The whole frames not yet taken, up to [`LOOK_FRAMES`] of them or the
    /// one that brings them to `most` bytes.
    fn look(&mut self, most: u64) -> Result<Vec<Vec<u8>>, Fault> {
        if self.frames < self.from {
            let mut left = self.from - self.frames;
            self.read_on(|_| {
                left -= 1;
                left > 0
            })?;
            if left > 0 {
                return Err(Fault::Theirs(refuse(
                    "an agent's tap holds fewer entries than were read of it",
                    format!(
                        "file={}, entries={}, read={}",
                        self.path.display(),
                        self.frames,
                        self.from
                    ),
                )));
            }
        }
        let (mut out, mut bytes) = (Vec::new(), 0);
        let end = self.read_on(|frame| {
            out.push(frame.to_vec());
            bytes += frame.len() as u64;
            bytes < most && out.len() < LOOK_FRAMES
        });
        // What is good before a fault is taken; the fault stands there still.
        match end {
            Err(e) if out.is_empty() => Err(e),
            _ => Ok(out),
        }
    }
}

/// An agent's tap as the coordinator reads it.
enum Tap {
    Log(TapReader),
    /// The form of a run recorded before 2026-12-25.
    Folder(Queue),
}

impl Tap {
    /// The tap in the agent's folder `dir`, to be read from the entry after
    /// the first `read`. The file is the tap where anything stands at its
    /// name: a folder beside it is not looked at, and counts only where it is
    /// a real one that holds something.
    fn after(dir: &Path, read: u64) -> Result<Tap, Fault> {
        let (log, folder) = (dir.join(TAP_LOG), dir.join(TAP_DIR));
        let holds = || match holds_files(&folder) {
            Err(Fault::Theirs(_)) => Ok(true),
            held => held,
        };
        if standing(&log)?.is_none() && standing(&folder)?.is_some_and(|m| m.is_dir()) && holds()? {
            let mut q = Queue::from_place(folder, read + 1, FRAME_REST + MAX_ENTRY_BYTES);
            // It holds a file an entry, and only a record made before is read.
            q.names = usize::MAX;
            return Ok(Tap::Folder(q));
        }
        let mut tap = TapReader::new(log);
        tap.from = read;
        Ok(Tap::Log(tap))
    }

    fn look(&mut self) -> Result<Vec<Vec<u8>>, Fault> {
        match self {
            Tap::Log(t) => t.look(LOOK_BYTES),
            Tap::Folder(q) => q.read_some(LOOK_FRAMES),
        }
    }

    /// What is written from now on is not looked at.
    fn seal(&mut self) -> Result<(), Fault> {
        match self {
            Tap::Log(t) => t.sealed = true,
            Tap::Folder(q) => q.seal()?,
        }
        Ok(())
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

/// The name of an agent's tap, and of the folder that was one before.
const TAP_LOG: &str = "tap.log";
const TAP_DIR: &str = "tap";

/// One agent's end of a spool: the loop's [`BusPort`].
#[derive(Debug)]
pub struct SpoolEndpoint {
    agent: Vec<u8>,
    identity: Digest32,
    up: Queue,
    down: Queue,
    tap: TapWriter,
}

impl SpoolEndpoint {
    /// The endpoint of `agent` under the spool `root`. Creates the agent's
    /// queues when missing; each must hold no file, and no tap be there.
    pub fn open(root: &Path, agent: &[u8]) -> Result<SpoolEndpoint, OmError> {
        let dir = agent_dir(root, agent)?;
        let whose = format!("agent={}", name(agent));
        no_tap(&dir, &whose)?;
        for q in ["up", "down"] {
            Queue::open_empty(dir.join(q), MAX_MESSAGE_BYTES, &whose)?;
        }
        Ok(SpoolEndpoint::of(agent, &dir))
    }

    fn of(agent: &[u8], dir: &Path) -> SpoolEndpoint {
        let mut id = b"om-coord-spool-endpoint-v1\0".to_vec();
        id.extend_from_slice(agent);
        let queue = |of: &str| Queue::reader(dir.join(of), MAX_MESSAGE_BYTES);
        SpoolEndpoint {
            agent: agent.to_vec(),
            identity: sha256(&id),
            up: queue("up"),
            down: queue("down"),
            tap: TapWriter::new(dir),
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
        let tapped = match standing(&dir)? {
            Some(_) => read_tap(root, agent)?.chain,
            None => None,
        };
        if tapped.map(|t| t.head()) != shared.last().map(|e| e.digest()) {
            return Err(refuse(
                "the agent's tap does not hold its entries before the turn: a coordinated run \
                 goes on only with its coordinator, by `om-loop dispatch --from`",
                format!("agent={}, dir={}", name(agent), dir.display()),
            ));
        }
        let queue = |of: &str, held: &[Digest32], whole: bool| {
            let mut queue = Queue::reader(dir.join(of), MAX_MESSAGE_BYTES);
            let there: Vec<Digest32> = queue
                .read_all(u64::MAX)?
                .iter()
                .map(|m| sha256(m))
                .collect();
            if !there.starts_with(held) || (whole && there.len() != held.len()) {
                return Err(refuse(
                    "a spool queue does not hold the agent's messages before the turn",
                    format!("agent={}, queue={of}", name(agent)),
                ));
            }
            queue.next = held.len() as u64 + 1;
            Ok(queue)
        };
        let mut end = SpoolEndpoint {
            up: queue("up", &place.sent, true)?,
            down: queue("down", &place.taken, false)?,
            ..SpoolEndpoint::of(agent, &dir)
        };
        end.tap.go_on(shared)?;
        Ok(end)
    }

    pub fn agent(&self) -> &[u8] {
        &self.agent
    }
}

/// Lays in the empty spool `to` what `agent` had tapped and sent at `place`,
/// from the spool `from` of its finished run (packet TEAM-STEP), where the
/// coordinator took the up messages `took` of it, in this order: one of them
/// that is gone or another is refused. With no place its queues are made and
/// stay empty.
pub fn lay(
    from: &Path,
    to: &Path,
    agent: &[u8],
    place: Option<&Place>,
    took: &[Digest32],
) -> Result<(), OmError> {
    let (old, new) = (agent_dir(from, agent)?, agent_dir(to, agent)?);
    let whose = format!("agent={}", name(agent));
    no_tap(&new, &whose)?;
    let mut up = Queue::open_empty(new.join("up"), MAX_MESSAGE_BYTES, &whose)?;
    Queue::open_empty(new.join("down"), MAX_MESSAGE_BYTES, &whose)?;
    let Some(place) = place else {
        return Ok(());
    };
    // At the end of a run its done message is there too.
    let sent = place.sent.len() + usize::from(place.turn.is_none());
    let there = Queue::reader(old.join("up"), MAX_MESSAGE_BYTES).read_some(sent)?;
    for i in 0..sent.min(took.len().max(there.len())) {
        let (is, was) = (there.get(i), took.get(i).or(place.sent.get(i)));
        match is.filter(|m| was.is_none_or(|was| sha256(m) == *was)) {
            Some(message) => up.write(message)?,
            None => {
                return Err(refuse(
                    "an agent's message is not there as its coordinator took it",
                    format!(
                        "{whose}, dir={}, message={}",
                        old.join("up").display(),
                        i + 1
                    ),
                ))
            }
        };
    }
    if place.entries == 0 {
        return Ok(());
    }
    let (frames, _) = tap_frames(&old, place.entries as u64)?;
    let mut tap = TapWriter::new(&new);
    frames.iter().try_for_each(|f| tap.append(f))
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
        Ok(self.down.read_new()?)
    }

    fn wait(&mut self, millis: u64) -> Result<Vec<Vec<u8>>, OmError> {
        let start = Instant::now();
        let limit = Duration::from_millis(millis);
        let mut got = Vec::new();
        loop {
            got.extend(self.down.read_new()?);
            let spent = start.elapsed();
            if got.iter().any(|m| BusMessage::ends_wait(m)) || spent >= limit {
                return Ok(got);
            }
            let step = (limit - spent).min(Duration::from_millis(WAIT_STEP_MILLIS));
            std::thread::sleep(step);
        }
    }

    /// Appends the entry's tap frame to the tap; it must be the next entry
    /// of the chain.
    fn sealed(&mut self, entry: &LoopReceipt) -> Result<(), OmError> {
        if entry.body().seq != self.tap.next {
            return Err(refuse(
                "a sealed entry is not the next of this agent's tap",
                format!(
                    "agent={}, seq={}, next={}",
                    name(&self.agent),
                    entry.body().seq,
                    self.tap.next
                ),
            ));
        }
        self.tap.append(&tap_frame(entry))
    }
}

struct AgentQueues {
    up: Queue,
    down: Queue,
    tap: Tap,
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
    /// Creates each agent's queues under `root`; each must hold no file, and
    /// no agent have a tap yet: its endpoint makes it.
    /// Refuses no agent or an agent named twice.
    pub fn open(root: &Path, agents: &[Vec<u8>]) -> Result<SpoolCoordinator, OmError> {
        if agents.is_empty() {
            return Err(refuse("a spool with no agent", "agents=0"));
        }
        let mut map = BTreeMap::new();
        for a in agents {
            let dir = agent_dir(root, a)?;
            let whose = format!("agent={}", name(a));
            no_tap(&dir, &whose)?;
            let mut q = AgentQueues {
                up: Queue::open_empty(dir.join("up"), MAX_MESSAGE_BYTES, &whose)?,
                down: Queue::open_empty(dir.join("down"), MAX_MESSAGE_BYTES, &whose)?,
                tap: Tap::Log(TapReader::new(dir.join(TAP_LOG))),
            };
            q.down.keep_home()?;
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
        self.seat = Some(Queue::open_empty(
            seat_queue_dir(&self.root),
            MAX_SEAT_ACT_BYTES,
            "seat",
        )?);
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
        let next = u64::from(taken) + 1;
        self.seat = Some(Queue::from_place(dir, next, MAX_SEAT_ACT_BYTES));
        Ok(self)
    }

    /// The coordinator's side of a spool whose coordinator died, opened
    /// again: each agent's tap is read from the entry after the `tap_read`
    /// entries its chain says were read, its up queue from the message
    /// after the `up_taken` ones, and the `.tmp-` files the dead coordinator
    /// left in the down queues are removed (it is their only writer). A
    /// folder, a queue or a tap that is gone or wrong is found by the first
    /// look at it, as that agent's loss. Returns the side and the count of
    /// files removed.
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
            let next = u64::from(p.up_taken) + 1;
            let mut q = AgentQueues {
                up: Queue::from_place(dir.join("up"), next, MAX_MESSAGE_BYTES),
                down: Queue::reader(dir.join("down"), MAX_MESSAGE_BYTES),
                tap: Tap::after(&dir, p.tap_read)?,
            };
            q.down.keep_home()?;
            if q.down.home != Some((0, 0)) {
                removed += q.down.remove_stale();
            }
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
        let sent = self.queues(agent)?.down.write_at(u64::from(seq), message);
        Ok(sent.unwrap_or_else(|e| match e {
            Fault::Theirs(e) => Delivery::Undeliverable(e.to_string()),
            Fault::Ours(e) => Delivery::NotNow(e.to_string()),
        }))
    }

    fn take_up(&mut self, agent: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
        self.queues(agent)?.up.read_some(LOOK_MESSAGES)
    }

    fn tap(&mut self, agent: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
        self.queues(agent)?.tap.look()
    }

    /// What a message rests on is in the tap that is read after this: the end
    /// of a `tap.log` is taken at the look that follows.
    fn no_more(&mut self) -> Result<(), Fault> {
        for q in self.agents.values_mut() {
            q.up.seal()?;
            q.tap.seal()?;
        }
        self.seat.iter_mut().try_for_each(Queue::seal)
    }

    fn take_seat(&mut self) -> Result<Vec<Vec<u8>>, Fault> {
        match &mut self.seat {
            Some(q) => q.read_new(),
            None => Err(Fault::Theirs(refuse(
                "the coordinator's policy has the seat on and its spool has no seat queue; \
                 open the spool with_seat",
                format!("root={}", self.root.display()),
            ))),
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
        let held = Queue::reader(dir.clone(), MAX_SEAT_ACT_BYTES).read_all(u64::MAX)?;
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
            queue: Queue::from_place(dir, held.len() as u64 + 1, MAX_SEAT_ACT_BYTES),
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

/// What an agent's tap holds.
#[derive(Debug)]
pub struct TapRead {
    /// The chain of its whole entries; `None` when it has none.
    pub chain: Option<LoopLog>,
    /// The bytes after the last entry read. After the last whole one: a frame
    /// its agent is writing, or died writing. Never taken for an entry.
    pub left_over: u64,
}

/// An agent's tap, of either form, read from its first entry and verified
/// as a loop log (every frame's digest, `seq` and `prev`, the order of a
/// run) against the digest its last whole frame carries.
pub fn read_tap(root: &Path, agent: &[u8]) -> Result<TapRead, OmError> {
    Ok(read_tap_to(root, agent, None)?)
}

/// An agent's tap as the coordinator's chain `log` has it: the entries that
/// were read, which must be there and end at the digest the last `Read` entry
/// names. No decision rests on what comes after them, and anyone who can
/// write the agent's folder may have added it: it is counted
/// ([`TapRead::left_over`]) and not read. So is all of a tap of which nothing
/// was read. An error says whose it is: one of this process is no word on
/// the tap.
pub fn read_recorded_tap(root: &Path, agent: &[u8], log: &CoordLog) -> Result<TapRead, Fault> {
    if let read @ Some(_) = log.read_of(agent) {
        return read_tap_to(root, agent, read);
    }
    let left_over = match Tap::after(&agent_dir(root, agent)?, 0)? {
        Tap::Log(t) => standing(&t.path)?.map_or(0, |m| m.len()),
        Tap::Folder(q) => q.behind()?,
    };
    Ok(TapRead {
        chain: None,
        left_over,
    })
}

/// The first `most` frames of the tap in an agent's folder `dir`, and the
/// bytes after them.
fn tap_frames(dir: &Path, most: u64) -> Result<(Vec<Vec<u8>>, u64), Fault> {
    let mut frames = Vec::new();
    let rest = match Tap::after(dir, 0)? {
        Tap::Log(mut t) => t.read_on(|frame| {
            frames.push(frame.to_vec());
            (frames.len() as u64) < most
        })?,
        Tap::Folder(mut q) => {
            frames = q.read_all(most)?;
            q.behind()?
        }
    };
    Ok((frames, rest))
}

/// The whole tap, or the first entries of it, as many as `read` says, the
/// last of the digest it says.
fn read_tap_to(root: &Path, agent: &[u8], read: Option<(u64, Digest32)>) -> Result<TapRead, Fault> {
    let most = read.map_or(u64::MAX, |(entries, _)| entries);
    let dir = agent_dir(root, agent)?;
    let there = fs::metadata(&dir).map_err(|e| failed("cannot find an agent's folder", &dir, e))?;
    if !there.is_dir() {
        let at = format!("dir={}", dir.display());
        return Err(refuse("a spool has no such agent", at).into());
    }
    let (frames, left_over) = tap_frames(&dir, most)?;
    let entries = frames.len() as u64;
    if let Some((want, _)) = read {
        if entries < want {
            return Err(refuse(
                "an agent's tap holds fewer entries than were read of it",
                format!("dir={}, entries={entries}, read={want}", dir.display()),
            )
            .into());
        }
    }
    let Some(last) = frames.last() else {
        return Ok(TapRead {
            chain: None,
            left_over,
        });
    };
    let Some(head) = last.last_chunk::<32>().copied() else {
        return Err(refuse(
            "a tap frame is shorter than its length and digest",
            format!("dir={}", dir.display()),
        )
        .into());
    };
    let mut bytes = LOOP_LOG_MAGIC.to_vec();
    bytes.extend_from_slice(&LOOP_LOG_VERSION.to_le_bytes());
    frames.iter().for_each(|f| bytes.extend_from_slice(f));
    let head = read.map_or(Digest32(head), |(_, head)| head);
    let chain = LoopLog::decode_verified(&bytes, head).map_err(|e| {
        refuse(
            "an agent's tap is not a verified chain",
            format!("agent={}, dir={}, cause={e}", name(agent), dir.display()),
        )
    })?;
    Ok(TapRead {
        chain: Some(chain),
        left_over,
    })
}

/// The chain of [`read_tap`], for a reader to whom an entry that was never
/// finished is no entry.
pub fn read_tap_chain(root: &Path, agent: &[u8]) -> Result<Option<LoopLog>, OmError> {
    read_tap(root, agent).map(|t| t.chain)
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
                lost: false,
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

    /// A nudge the coordinator sent before it took the proposal is there when
    /// the wait starts. It is no answer: a wait that ended on it would read
    /// as silence, and the run would go on before the answer came.
    #[test]
    fn a_wait_does_not_end_on_a_nudge() {
        use om_harness::ir::harness_loop::bus::{BusBody, CallAt, Signal, Verdict};
        let message = |seq, body| {
            BusMessage {
                agent: b"a".to_vec(),
                run: Digest32([1; 32]),
                seq,
                body,
            }
            .encode()
            .unwrap()
        };
        let nudge = message(
            1,
            BusBody::Nudge {
                signal: Signal::RepeatedCall,
                evidence: vec![CallAt { turn: 1, call: 0 }],
                text: b"the same call again".to_vec(),
            },
        );
        let answer = message(
            2,
            BusBody::Answer {
                proposal: Digest32([2; 32]),
                verdict: Verdict::Approve,
            },
        );
        let root = dir("nudged");
        let mut c = SpoolCoordinator::open(&root.0, &agents()).unwrap();
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        let mut b = SpoolEndpoint::open(&root.0, b"b").unwrap();
        c.send_down(b"a", 1, &nudge).unwrap();
        let (late, sent) = (answer.clone(), nudge.clone());
        let writer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(60));
            c.send_down(b"a", 2, &late).unwrap();
            c
        });
        assert_eq!(a.wait(10_000).unwrap(), vec![nudge, answer]);
        // With no answer the wait lasts its time, and what came is given.
        let mut c = writer.join().unwrap();
        c.send_down(b"b", 1, &sent).unwrap();
        let t = Instant::now();
        assert_eq!(b.wait(40).unwrap(), vec![sent]);
        assert!(t.elapsed() >= Duration::from_millis(40));
    }

    /// The file of a place may be missing from a listing it was named during.
    #[test]
    fn a_file_that_one_listing_missed_is_no_gap() {
        let root = dir("listing");
        let mut w = Queue::open_empty(root.0.clone(), 1, "test").unwrap();
        for n in 1..=5 {
            w.write(&[n]).unwrap();
        }
        let mut r = Queue::reader(root.0.clone(), 1);
        // Reads by listings that lack the places named, in turn, and says how
        // many were asked for.
        let mut read = |lacks: &[&[u64]]| {
            let mut asked = 0;
            let got = r.read_listed(|q| {
                let (mut l, _) = q.list()?;
                l.retain(|seq, _| !lacks[asked].contains(seq));
                asked += 1;
                Ok((l, None))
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
        let mut undelivered = |seq, message: &[u8]| match c.send_down(b"a", seq, message).unwrap() {
            Delivery::Undeliverable(why) => why,
            other => panic!("{other:?}"),
        };
        let e = undelivered(2, b"other");
        assert!(e.contains("another message holds"), "{e}");
        let e = undelivered(9, b"far");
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
            lost: false,
        };
        let (mut c, removed) =
            SpoolCoordinator::reopen(&root.0, &[pos(b"a", 1), pos(b"b", 0)]).unwrap();
        assert_eq!(removed, 1);
        assert!(!stale.exists());
        assert_eq!(c.take_up(b"a").unwrap(), vec![b"u2".to_vec()]);
        assert_eq!(c.send_down(b"a", 1, b"d1").unwrap(), Delivery::AlreadyThere);
        assert_eq!(c.send_down(b"a", 2, b"d2").unwrap(), Delivery::Written);
        assert_eq!(a.poll().unwrap(), vec![b"d1".to_vec(), b"d2".to_vec()]);
        // An agent whose folder is gone is that agent's fault, at its look.
        let (mut c, _) = SpoolCoordinator::reopen(&root.0, &[pos(b"zz", 0)]).unwrap();
        assert!(matches!(c.take_up(b"zz"), Err(Fault::Theirs(_))));
    }

    /// A frame of `n` bytes, as the reader of a tap sees one.
    fn frame(n: usize) -> Vec<u8> {
        let body = vec![n as u8; n];
        let mut out = (n as u32).to_le_bytes().to_vec();
        out.extend_from_slice(&body);
        out.extend_from_slice(&sha256(&body).0);
        out
    }

    /// The chain of a run of `turns` turns.
    fn chain(turns: u32) -> LoopLog {
        use super::super::monitor::tests::{open, start, turn, C};
        use om_harness::ir::harness_loop::LoopEntryBody;
        let kinds = std::iter::once(open()).chain(
            (1..=turns).flat_map(|t| [start(t), turn(t, &[C(1, 1, false)], u64::from(t) * 10)]),
        );
        let mut bytes = LOOP_LOG_MAGIC.to_vec();
        bytes.extend_from_slice(&LOOP_LOG_VERSION.to_le_bytes());
        let mut prev = Digest32::ZERO;
        for (seq, kind) in (0..).zip(kinds) {
            let body = LoopEntryBody { prev, seq, kind }.encode();
            prev = sha256(&body);
            bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
            bytes.extend_from_slice(&body);
            bytes.extend_from_slice(&prev.0);
        }
        LoopLog::decode_verified(&bytes, prev).unwrap()
    }

    fn position(agent: &[u8], tap_read: u64) -> super::super::coordinator::BusPosition {
        super::super::coordinator::BusPosition {
            agent: agent.to_vec(),
            tap_read,
            up_taken: 0,
            lost: false,
        }
    }

    /// Runs `f` on a thread of its own: an open that waits for a pipe's
    /// other end fails the test instead of holding it.
    fn at_once<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        let (tell, told) = std::sync::mpsc::channel();
        std::thread::spawn(move || tell.send(f()).ok());
        told.recv_timeout(Duration::from_secs(20))
            .expect("it does not wait")
    }

    /// Finding COO-4 (audit probe A6). What stands at a file's name is looked
    /// at before a byte of it is read, in a queue and at the tap.
    #[test]
    fn only_a_regular_file_of_a_size_its_queue_can_hold_is_read() {
        let root = dir("kinds");
        let mut side = SpoolCoordinator::open(&root.0, &agents()).unwrap();
        let elsewhere = root.0.join("elsewhere");
        fs::write(&elsewhere, b"elsewhere").unwrap();
        let queued = root
            .0
            .join("a/up")
            .join(file_name(1, &sha256(b"elsewhere")));
        let tap = root.0.join("b/tap.log");
        type Make = fn(&Path, &Path);
        let kinds: [(&str, Make); 3] = [
            ("it is a link", |at, elsewhere| {
                std::os::unix::fs::symlink(elsewhere, at).unwrap()
            }),
            ("it is a folder", |at, _| fs::create_dir(at).unwrap()),
            ("it is a pipe", |at, _| {
                let made = std::process::Command::new("mkfifo").arg(at).status();
                assert!(made.unwrap().success());
            }),
        ];
        for (wants, make) in kinds {
            make(&queued, &elsewhere);
            make(&tap, &elsewhere);
            let (up, tapped);
            (side, up, tapped) = at_once(move || {
                let (up, tapped) = (side.take_up(b"a"), side.tap(b"b"));
                (side, up, tapped)
            });
            for (got, at) in [(up, &queued), (tapped, &tap)] {
                let e = got.unwrap_err().to_string();
                assert!(
                    e.contains(wants) && e.contains(&at.display().to_string()),
                    "{e}"
                );
                if at.is_dir() && !at.is_symlink() {
                    fs::remove_dir(at).unwrap();
                } else {
                    fs::remove_file(at).unwrap();
                }
            }
        }
        // 2 GB that take no room on the disk. The tap has no bound as a
        // whole; its first frame, of no bytes, has not their digest.
        for at in [&queued, &tap] {
            fs::File::create(at).unwrap().set_len(2 << 30).unwrap();
        }
        let e = side.take_up(b"a").unwrap_err().to_string();
        assert!(e.contains("len=2147483648, limit=55964"), "{e}");
        let e = side.tap(b"b").unwrap_err().to_string();
        assert!(e.contains("not the digest of its body"), "{e}");
    }

    /// The bounds are the encodings' own: the longest of each is as long as
    /// its queue takes, and goes through.
    #[test]
    fn the_longest_message_of_each_queue_goes_through_and_no_longer_one() {
        use super::super::seat::{SeatAct, SeatKind};
        use om_harness::ir::harness_loop::bus::{
            Ask, AskKind, BusBody, BusMessage, CallAt, Proposal, Trigger, Verdict,
        };
        let root = dir("longest");
        let agent = vec![b'a'; 64];
        let mut side = SpoolCoordinator::open(&root.0, std::slice::from_ref(&agent))
            .unwrap()
            .with_seat()
            .unwrap();
        let mut end = SpoolEndpoint::open(&root.0, &agent).unwrap();
        let (d, text) = (Digest32([1; 32]), vec![b'x'; MAX_BUS_TEXT_BYTES]);
        let proposal = Proposal {
            goal: d,
            number: 1,
            trigger: Trigger::Ordered { order: d },
            tried: (1..=MAX_PROPOSAL_LIST as u32).map(|n| (n, d)).collect(),
            findings: vec![d; MAX_PROPOSAL_LIST],
            failed_calls: (1..=MAX_FAILED_CALLS as u32)
                .map(|turn| CallAt { turn, call: 0 })
                .collect(),
            known: vec![d; MAX_PROPOSAL_LIST],
            why: text.clone(),
            approach: text.clone(),
            research: Some(d),
            hypothesis: Some(d),
            ask: Some(Ask {
                kind: AskKind::Question,
                text: text.clone(),
            }),
        };
        let message = BusMessage {
            agent: agent.clone(),
            run: d,
            seq: 1,
            body: BusBody::Proposal(Box::new(proposal)),
        }
        .encode()
        .unwrap();
        assert_eq!((message.len(), MAX_MESSAGE_BYTES), (55_964, 55_964));
        end.send(&message).unwrap();
        assert_eq!(
            side.take_up(&agent).unwrap(),
            std::slice::from_ref(&message)
        );
        let act = SeatAct {
            principal: d,
            seq: 1,
            agent: agent.clone(),
            kind: SeatKind::Answer {
                proposal: d,
                verdict: Verdict::Amend(text),
            },
        };
        let bytes = act.encode().unwrap();
        assert_eq!((bytes.len(), MAX_SEAT_ACT_BYTES), (16_541, 16_541));
        SeatWriter::open(&root.0).unwrap().write(&act).unwrap();
        assert_eq!(side.take_seat().unwrap(), [bytes]);

        let e = end
            .send(&[message, vec![0]].concat())
            .unwrap_err()
            .to_string();
        assert!(e.contains("len=55965, max=55964"), "{e}");
        assert!(side.take_up(&agent).unwrap().is_empty());
    }

    /// Finding 7 of review 2: what is good before a bad
    /// file is handed over, once, and the bad one is met again.
    #[test]
    fn a_reading_that_fails_loses_nothing_before_the_fault() {
        let root = dir("keeps");
        let mut side = SpoolCoordinator::open(&root.0, &agents()).unwrap();
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        a.send(b"one").unwrap();
        a.send(b"two").unwrap();
        let two = root.0.join("a/up").join(file_name(2, &sha256(b"two")));
        fs::write(&two, b"not").unwrap();
        assert_eq!(side.take_up(b"a").unwrap(), [b"one"]);
        for _ in 0..2 {
            assert!(side.take_up(b"a").is_err());
        }
        fs::write(&two, b"two").unwrap();
        assert_eq!(side.take_up(b"a").unwrap(), [b"two"]);
        // Sealed, too, and there it is met for good.
        let three = root.0.join("a/up").join(file_name(3, &sha256(b"three")));
        let four = root.0.join("a/up").join(file_name(4, &sha256(b"four")));
        fs::write(&three, b"three").unwrap();
        fs::write(&four, b"not").unwrap();
        side.no_more().unwrap();
        assert_eq!(side.take_up(b"a").unwrap(), [b"three"]);
        assert!(side.take_up(b"a").is_err() && side.take_up(b"a").is_err());
    }

    /// Finding COO-6 (audit probes A3 and A10): one file, for its owner
    /// alone, and what was read of it is not read again.
    #[test]
    fn a_tap_is_one_file_read_on_from_where_the_last_look_stopped() {
        use std::os::unix::fs::PermissionsExt;
        let root = dir("tap");
        let log = chain(200);
        let mut side = SpoolCoordinator::open(&root.0, &agents()).unwrap();
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        let path = root.0.join("a/tap.log");
        assert!(side.tap(b"a").unwrap().is_empty() && !path.exists());
        let (most, last) = log.entries().split_at(log.len() - 1);
        for e in most {
            a.sealed(e).unwrap();
        }
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(!root.0.join("a/tap").exists());
        let frames: Vec<_> = most.iter().map(tap_frame).collect();
        assert_eq!(side.tap(b"a").unwrap(), frames);
        assert_eq!(fs::read(&path).unwrap(), frames.concat());
        // All that was read is made nonsense: a reader that came back to a
        // byte of it would refuse it.
        let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.write_all_at(&vec![0xff; frames.concat().len()], 0)
            .unwrap();
        assert!(side.tap(b"a").unwrap().is_empty());
        a.sealed(&last[0]).unwrap();
        assert_eq!(side.tap(b"a").unwrap(), [tap_frame(&last[0])]);
    }

    #[test]
    fn an_unfinished_frame_waits_and_a_damaged_or_shortened_tap_is_refused() {
        let root = dir("halves");
        fs::create_dir_all(&root.0).unwrap();
        let path = root.0.join("tap.log");
        let (one, two) = (frame(300), frame(MAX_ENTRY_BYTES));
        // Cut in the length, at its end, in the body and in the digest.
        for cut in [1, 4, 5, 40_000, two.len() - 1] {
            fs::write(&path, [&one, &two[..cut]].concat()).unwrap();
            let mut tap = TapReader::new(path.clone());
            assert_eq!(tap.look(u64::MAX).unwrap().concat(), one, "cut={cut}");
            assert!(tap.look(u64::MAX).unwrap().is_empty());
            assert_eq!(tap.read_on(|_| true).unwrap(), cut as u64);
            let mut file = fs::OpenOptions::new().append(true).open(&path).unwrap();
            file.write_all(&two[cut..]).unwrap();
            assert_eq!(tap.look(u64::MAX).unwrap().concat(), two, "cut={cut}");
        }
        // Shorter than what was read.
        let mut tap = TapReader::new(path.clone());
        assert_eq!(tap.look(u64::MAX).unwrap().len(), 2);
        let whole = (one.len() + two.len()) as u64;
        fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(whole - 1)
            .unwrap();
        let e = tap.look(u64::MAX).unwrap_err().to_string();
        assert!(
            e.contains(&format!("len={}, read={whole}", whole - 1)),
            "{e}"
        );

        // A wrong digest, and a length no entry has though nothing follows
        // it. The whole frame before is taken first.
        let mut wrong = frame(20);
        wrong[10] ^= 1;
        let long = (MAX_ENTRY_BYTES as u32 + 1).to_le_bytes().to_vec();
        for (bad, wants) in [(wrong, "not the digest"), (long, "longer than any entry")] {
            fs::write(&path, [one.clone(), bad].concat()).unwrap();
            let mut tap = TapReader::new(path.clone());
            assert_eq!(tap.look(u64::MAX).unwrap().concat(), one);
            for _ in 0..2 {
                let e = tap.look(u64::MAX).unwrap_err().to_string();
                assert!(
                    e.contains(wants) && e.contains("offset=336, frame=1"),
                    "{e}"
                );
                assert!(e.contains(&path.display().to_string()), "{e}");
            }
            fs::write(&path, [one.clone(), frame(20)].concat()).unwrap();
            assert_eq!(tap.look(u64::MAX).unwrap(), [frame(20)]);
        }
    }

    #[test]
    fn one_look_is_bounded_and_the_next_goes_on() {
        let root = dir("bound");
        fs::create_dir_all(&root.0).unwrap();
        let path = root.0.join("tap.log");
        // Frames of 136 bytes, and more than one piece of them.
        let frames = vec![frame(100); 1000];
        fs::write(&path, frames.concat()).unwrap();
        let mut tap = TapReader::new(path);
        let mut looks = Vec::new();
        loop {
            let got = tap.look(300 * 136 - 1).unwrap();
            if got.is_empty() {
                break;
            }
            assert!(got.iter().all(|f| *f == frames[0]));
            looks.push(got.len());
        }
        assert_eq!(looks, [300, 300, 300, 100]);
    }

    #[test]
    fn an_endpoint_whose_append_failed_takes_no_other_entry() {
        let root = dir("append");
        let log = chain(2);
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        a.sealed(&log.entries()[0]).unwrap();
        let path = root.0.join("a/tap.log");
        // Its file, open for reading only: the write fails.
        a.tap.file = Some(fs::File::open(&path).unwrap());
        let e = a.sealed(&log.entries()[1]).unwrap_err().to_string();
        assert!(e.contains("cannot append") && e.contains("seq=1"), "{e}");
        a.tap.file = Some(fs::OpenOptions::new().append(true).open(&path).unwrap());
        let e = a.sealed(&log.entries()[1]).unwrap_err().to_string();
        assert!(e.contains("an earlier append"), "{e}");
        assert_eq!(fs::read(&path).unwrap(), tap_frame(&log.entries()[0]));
    }

    /// Review 1, planted fault 7: a tap made by another writer after this
    /// endpoint opened is not written into.
    #[test]
    fn an_endpoint_does_not_write_into_a_tap_it_did_not_make() {
        let root = dir("made");
        let log = chain(1);
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        let path = root.0.join("a/tap.log");
        fs::write(&path, b"another's").unwrap();
        let e = a.sealed(&log.entries()[0]).unwrap_err().to_string();
        assert!(e.contains("another writer"), "{e}");
        assert_eq!(fs::read(&path).unwrap(), b"another's");
    }

    /// Review 1, finding 4: an idle look lists nothing, a look after a change
    /// does, and a folder of too many names is refused.
    #[test]
    fn an_unchanged_queue_is_not_listed_and_one_of_too_many_names_is_refused() {
        let root = dir("idle");
        let mut w = Queue::open_empty(root.0.clone(), 9, "test").unwrap();
        let mut r = Queue::reader(root.0.clone(), 9);
        w.write(b"one").unwrap();
        assert_eq!(r.read_some(9).unwrap(), [b"one"]);
        // Too fresh to be trusted: the clock may not have moved between a
        // listing and a file named after it.
        r.names = 0;
        assert!(r
            .read_some(9)
            .unwrap_err()
            .to_string()
            .contains("more names"));
        r.names = 9;
        assert!(r.read_some(9).unwrap().is_empty());
        std::thread::sleep(SETTLED);
        // The listing that settles it, and from then on none.
        assert!(r.read_some(9).unwrap().is_empty());
        r.names = 0;
        for _ in 0..3 {
            assert!(r.read_some(9).unwrap().is_empty());
        }
        w.write(b"two").unwrap();
        assert!(r
            .read_some(9)
            .unwrap_err()
            .to_string()
            .contains("more names"));
        r.names = 9;
        assert_eq!(r.read_some(9).unwrap(), [b"two"]);
        for n in 0..9 {
            fs::write(root.0.join(format!(".tmp-{n}")), b"").unwrap();
        }
        let e = r.read_some(9).unwrap_err().to_string();
        assert!(e.contains("more names") && e.contains("max=9"), "{e}");
    }

    /// Review 1, finding 4: a long queue is listed by its writer only when
    /// another changed it, and what the other did is then seen.
    #[test]
    fn the_writer_of_a_long_queue_lists_it_only_when_another_changed_it() {
        let root = dir("long-down");
        let mut q = Queue::open_empty(root.0.clone(), 9, "test").unwrap();
        for seq in 1..=SHORT_QUEUE + 1 {
            assert_eq!(q.write_at(seq, b"m").unwrap(), Delivery::Written);
        }
        let next = SHORT_QUEUE + 2;
        q.names = 0;
        assert_eq!(q.write_at(next, b"m").unwrap(), Delivery::Written);
        q.names = usize::MAX;
        std::thread::sleep(Duration::from_millis(50));
        let other = root.0.join(file_name(next + 1, &sha256(b"x")));
        fs::write(other, b"x").unwrap();
        let e = q.write_at(next + 1, b"m").unwrap_err().to_string();
        assert!(e.contains("another message holds"), "{e}");
        // A place twice, and one past the next, as in a short queue.
        assert_eq!(q.write_at(next, b"m").unwrap(), Delivery::AlreadyThere);
        assert!(q.write_at(next + 3, b"m").is_err());
    }

    #[test]
    fn a_reopened_side_reads_a_tap_on_from_the_entries_read() {
        let root = dir("reopen-tap");
        let log = chain(3);
        drop(SpoolCoordinator::open(&root.0, &agents()).unwrap());
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        for e in log.entries() {
            a.sealed(e).unwrap();
        }
        let frames: Vec<_> = log.entries().iter().map(tap_frame).collect();
        let reopen = |read| SpoolCoordinator::reopen(&root.0, &[position(b"a", read)]);
        for read in 0..=frames.len() {
            let (mut side, _) = reopen(read as u64).unwrap();
            assert_eq!(side.tap(b"a").unwrap(), frames[read..], "read={read}");
        }
        let (mut side, _) = reopen(8).unwrap();
        let e = side.tap(b"a").unwrap_err().to_string();
        assert!(e.contains("entries=7, read=8"), "{e}");
        // One that made no tap yet has none to lose.
        let (mut side, _) = SpoolCoordinator::reopen(&root.0, &[position(b"b", 0)]).unwrap();
        assert!(side.tap(b"b").unwrap().is_empty());
        let (mut side, _) = SpoolCoordinator::reopen(&root.0, &[position(b"b", 1)]).unwrap();
        assert!(matches!(side.tap(b"b"), Err(Fault::Theirs(_))));
    }

    /// The tap of a run recorded before 2026-12-25, one file an entry.
    #[test]
    fn a_tap_of_the_old_form_is_still_read() {
        let root = dir("old");
        let log = chain(3);
        drop(SpoolCoordinator::open(&root.0, &agents()).unwrap());
        let mut old = Queue::open_empty(root.0.join("a/tap"), usize::MAX, "test").unwrap();
        // The coordinator then made the folder, before the agent wrote.
        assert!(read_tap_chain(&root.0, b"a").unwrap().is_none());
        for e in log.entries() {
            old.write(&tap_frame(e)).unwrap();
        }
        let got = read_tap(&root.0, b"a").unwrap();
        assert_eq!((got.chain.unwrap().head(), got.left_over), (log.head(), 0));
        let (mut side, _) = SpoolCoordinator::reopen(&root.0, &[position(b"a", 5)]).unwrap();
        assert_eq!(side.tap(b"a").unwrap().len(), 2);
        // It is another run's to one that opens, and nothing beside a file.
        let e = SpoolEndpoint::open(&root.0, b"a").unwrap_err().to_string();
        assert!(e.contains("another run"), "{e}");
        fs::write(root.0.join("a/tap.log"), tap_frame(&log.entries()[0])).unwrap();
        assert_eq!(read_tap(&root.0, b"a").unwrap().chain.unwrap().len(), 1);
    }

    #[test]
    fn the_tap_of_an_agent_that_died_writing_gives_its_whole_entries() {
        let root = dir("died");
        let log = chain(2);
        drop(SpoolCoordinator::open(&root.0, &agents()).unwrap());
        assert!(read_tap_chain(&root.0, b"zz").is_err());
        let frames: Vec<_> = log.entries().iter().map(tap_frame).collect();
        let path = root.0.join("a/tap.log");
        let whole = frames.concat();
        let before = whole.len() - frames[4].len();
        for cut in 0..whole.len() {
            fs::write(&path, &whole[..cut]).unwrap();
            let got = read_tap(&root.0, b"a").unwrap();
            let (mut n, mut at) = (0, 0);
            while at + frames[n].len() <= cut {
                at += frames[n].len();
                n += 1;
            }
            assert_eq!(got.left_over, (cut - at) as u64);
            let entries = got.chain.map_or(0, |c| c.len());
            assert_eq!((entries, cut >= before), (n, n == 4), "cut={cut}");
        }
        fs::write(&path, &whole).unwrap();
        let chain = read_tap_chain(&root.0, b"a").unwrap().unwrap();
        assert_eq!(chain.head(), log.head());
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
        // A tap alone is enough.
        let root = dir("held-tap");
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        a.sealed(&chain(1).entries()[0]).unwrap();
        let e = SpoolEndpoint::open(&root.0, b"a").unwrap_err().to_string();
        assert!(e.contains("tap.log") && e.contains("another run"), "{e}");
        assert!(SpoolCoordinator::open(&root.0, &agents()).is_err());
        assert!(SpoolEndpoint::open(&root.0, b"a b").is_err());
        assert!(SpoolCoordinator::open(&root.0, &[]).is_err());
    }

    /// Finding 3 of review 2: which errors are the coordinator's own.
    #[test]
    fn what_this_process_lacks_is_not_the_agents_fault() {
        let of = |n| failed("x", Path::new("f"), std::io::Error::from_raw_os_error(n));
        for own in [24, 23, 28, 5, 12, 122] {
            assert!(matches!(of(own), Fault::Ours(_)), "{own}");
        }
        // `ENOENT`, `EACCES`, `ENOTDIR`, `ELOOP` (Linux).
        for theirs in [2, 13, 20, 40] {
            assert!(matches!(of(theirs), Fault::Theirs(_)), "{theirs}");
        }
    }

    /// Review 2, faults 9 and 11.
    #[test]
    fn a_folders_times_are_trusted_once_they_are_old_and_a_listing_was_good() {
        let root = dir("times");
        fs::create_dir(&root.0).unwrap();
        let mut q = Queue::reader(root.0.clone(), 9);
        let age = |q: &mut Queue| {
            if let Some(t) = &mut q.times {
                t.since -= SETTLED;
            }
        };
        for _ in 0..3 {
            assert!(!q.unchanged().unwrap());
        }
        age(&mut q);
        // The listing that follows this answer is the first to be trusted.
        assert!(!q.unchanged().unwrap() && q.unchanged().unwrap());
        // A listing whose files could not be read is not one, however old.
        let bad = root.0.join(file_name(1, &sha256(b"one")));
        fs::write(&bad, b"not").unwrap();
        for _ in 0..4 {
            assert!(q.read_new().is_err());
            age(&mut q);
        }
        fs::write(&bad, b"one").unwrap();
        assert_eq!(q.read_new().unwrap(), [b"one"]);
    }

    /// Review 2, faults 10 and 19: after the last look began, a message and a
    /// tap that was not there are not seen.
    #[test]
    fn a_sealed_side_sees_no_new_message_and_no_new_tap() {
        let root = dir("sealed");
        let mut side = SpoolCoordinator::open(&root.0, &agents()).unwrap();
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        a.send(b"one").unwrap();
        side.no_more().unwrap();
        a.send(b"two").unwrap();
        assert_eq!(side.take_up(b"a").unwrap(), [b"one"]);
        assert!(side.take_up(b"a").unwrap().is_empty());
        for _ in 0..2 {
            assert!(side.tap(b"a").unwrap().is_empty());
            if !root.0.join("a/tap.log").exists() {
                a.sealed(&chain(1).entries()[0]).unwrap();
            }
        }
    }

    /// Review 2, faults 12 and 13: neither an agent's folder nor its queue is
    /// followed as a link, to write or to tidy up.
    #[test]
    fn a_link_to_another_agents_queue_is_neither_written_nor_tidied() {
        for (gone, link) in [("a", "b"), ("a/down", "../b/down")] {
            let root = dir("linked");
            drop(SpoolCoordinator::open(&root.0, &agents()).unwrap());
            let theirs = root.0.join("b/down").join(format!("{TMP}x"));
            fs::write(&theirs, b"").unwrap();
            fs::remove_dir_all(root.0.join(gone)).unwrap();
            std::os::unix::fs::symlink(link, root.0.join(gone)).unwrap();
            let (mut side, removed) =
                SpoolCoordinator::reopen(&root.0, &[position(b"a", 0)]).unwrap();
            let sent = side.send_down(b"a", 1, b"m").unwrap();
            assert!(matches!(sent, Delivery::Undeliverable(_)), "{sent:?}");
            assert_eq!(removed, 0);
            assert_eq!(fs::read_dir(root.0.join("b/down")).unwrap().count(), 1);
        }
    }

    /// Review 2, fault 15, and finding 2: the recorded part of a tap is held
    /// to the recorded digest, and only a real folder that holds something,
    /// with no file beside it, is a tap of the old form.
    #[test]
    fn a_recorded_tap_ends_at_the_recorded_digest_whatever_lies_about() {
        let root = dir("recorded");
        drop(SpoolCoordinator::open(&root.0, &agents()).unwrap());
        let (long, short) = (chain(3), chain(2));
        let at = root.0.join("a/tap.log");
        let bytes = |c: &LoopLog| c.entries().iter().flat_map(tap_frame).collect::<Vec<u8>>();
        let of = having_read;
        let read = |log: &CoordLog| read_recorded_tap(&root.0, b"a", log);
        fs::write(&at, bytes(&long)).unwrap();
        let got = read(&of(&long, 4)).unwrap();
        assert_eq!(got.chain.unwrap().len(), 4);
        assert_eq!(
            got.left_over,
            (bytes(&long).len() - bytes(&long.prefix(4).unwrap()).len()) as u64
        );
        // A whole chain, of the length read, and another one.
        let other = {
            let mut b = long.encode();
            b.truncate(b.len() - bytes(&long).len());
            let body = om_harness::ir::harness_loop::LoopEntryBody {
                prev: Digest32::ZERO,
                seq: 0,
                kind: match long.entries()[0].body().kind.clone() {
                    om_harness::ir::harness_loop::EntryKind::Open { model, window, .. } => {
                        om_harness::ir::harness_loop::EntryKind::Open {
                            plan: Digest32([1; 32]),
                            model,
                            window,
                        }
                    }
                    other => other,
                },
            }
            .encode();
            let head = sha256(&body);
            b.extend_from_slice(&(body.len() as u32).to_le_bytes());
            b.extend_from_slice(&body);
            b.extend_from_slice(&head.0);
            LoopLog::decode_verified(&b, head).unwrap()
        };
        fs::write(&at, bytes(&other)).unwrap();
        assert!(read(&of(&long, 1)).is_err() && read(&of(&other, 1)).is_ok());
        // Nothing beside the file is looked at.
        fs::write(&at, bytes(&short)).unwrap();
        let log = of(&short, 5);
        let folder = root.0.join("a/tap");
        fs::write(&folder, b"").unwrap();
        assert!(read(&log).is_ok());
        fs::remove_file(&folder).unwrap();
        fs::create_dir(&folder).unwrap();
        fs::write(folder.join("x"), b"").unwrap();
        assert!(read(&log).is_ok());
        // Without it the folder counts, but not a link to one.
        fs::remove_file(&at).unwrap();
        let e = read(&log).unwrap_err().to_string();
        assert!(e.contains("not named SEQ-DIGEST"), "{e}");
        fs::rename(&folder, root.0.join("b/tap")).unwrap();
        std::os::unix::fs::symlink("../b/tap", &folder).unwrap();
        let e = read(&log).unwrap_err().to_string();
        assert!(e.contains("fewer entries"), "{e}");
    }

    /// The chain of a coordinator that read the first `n` entries of a.
    fn having_read(entries: &LoopLog, n: usize) -> CoordLog {
        use om_harness::ir::harness_loop::bus::CoordKind;
        let mut log = CoordLog::default();
        let policy = Digest32([2; 32]);
        let agents = agents();
        log.mint(CoordKind::Open { policy, agents }).unwrap();
        if n > 0 {
            log.mint(CoordKind::Read {
                agent: b"a".to_vec(),
                run: entries.entries()[0].digest(),
                upto: n as u64 - 1,
                head: entries.entries()[n - 1].digest(),
            })
            .unwrap();
        }
        log
    }

    /// Review 3, finding 5: a gap, a name that is none, two files for one
    /// place and a bad file do not take along what is in order before them,
    /// and are met by the next reading, after the last look began too.
    #[test]
    fn what_is_in_order_before_a_fault_is_taken_and_the_fault_is_met_next() {
        let name = |seq, of: &[u8]| file_name(seq, &sha256(of));
        for (bad, why) in [
            (vec![name(4, b"x")], "has a gap"),
            (vec!["core".to_string()], "not named SEQ-DIGEST"),
            (vec![name(3, b"x"), name(3, b"y")], "hold one place"),
            (vec![name(3, b"y")], "not the digest its name holds"),
        ] {
            for sealed in [false, true] {
                let root = dir("before");
                let mut side = SpoolCoordinator::open(&root.0, &agents()).unwrap();
                let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
                a.send(b"one").unwrap();
                a.send(b"two").unwrap();
                for file in &bad {
                    fs::write(root.0.join("a/up").join(file), b"x").unwrap();
                }
                if sealed {
                    side.no_more().unwrap();
                }
                assert_eq!(side.take_up(b"a").unwrap(), [b"one", b"two"], "{why}");
                for _ in 0..2 {
                    let e = side.take_up(b"a").unwrap_err();
                    assert!(
                        matches!(e, Fault::Theirs(_)) && e.to_string().contains(why),
                        "{e}"
                    );
                }
                // One that goes on from a queue goes on from none like it.
                let e = SpoolEndpoint::reopen(&root.0, b"a", &[]).unwrap_err();
                assert!(e.to_string().contains(why), "{e}");
            }
        }
    }

    /// Review 3, findings 2 and 3: what was never read of a tap is counted,
    /// in either form, and when nothing was read of it.
    #[test]
    fn what_was_never_read_of_a_tap_is_counted_whatever_it_is() {
        let root = dir("unread");
        drop(SpoolCoordinator::open(&root.0, &agents()).unwrap());
        let whole = chain(2);
        let read = |n: usize| {
            let got = read_recorded_tap(&root.0, b"a", &having_read(&whole, n)).unwrap();
            assert_eq!(got.chain.map_or(0, |c| c.len()), n);
            got.left_over
        };
        assert_eq!(read(0), 0);
        let (folder, frames) = (
            root.0.join("a/tap"),
            whole.entries().iter().map(tap_frame).collect::<Vec<_>>(),
        );
        let mut old = Queue::open_empty(folder.clone(), usize::MAX, "test").unwrap();
        for f in &frames[..3] {
            old.write(f).unwrap();
        }
        let len = |of: &[Vec<u8>]| of.concat().len() as u64;
        assert_eq!((read(3), read(2)), (0, len(&frames[2..3])));
        assert_eq!(read(0), len(&frames[..3]));
        // Not one entry, but bytes that nobody read; and a file for no place.
        fs::write(folder.join("core"), [0; 40]).unwrap();
        fs::write(folder.join(file_name(9, &sha256(b""))), [0; 7]).unwrap();
        assert_eq!((read(3), read(0)), (47, len(&frames[..3]) + 47));
        // The file is the tap where one stands, a link or a folder too.
        let log = root.0.join("a/tap.log");
        fs::write(&log, frames.concat()).unwrap();
        assert_eq!((read(5), read(0)), (0, len(&frames)));
        fs::remove_file(&log).unwrap();
        std::os::unix::fs::symlink("nowhere", &log).unwrap();
        assert_eq!(read(0), 7);
        fs::remove_dir_all(root.0.join("a")).unwrap();
        assert_eq!(read(0), 0);
    }

    /// Review 3, fault 10: a `tap.log` ends where it does when it is first
    /// looked at after the seal, so what a message taken rests on is read.
    #[test]
    fn a_tap_ends_at_the_first_look_after_the_seal() {
        let root = dir("tap-seal");
        let mut side = SpoolCoordinator::open(&root.0, &agents()).unwrap();
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        let log = chain(1);
        a.sealed(&log.entries()[0]).unwrap();
        side.no_more().unwrap();
        a.sealed(&log.entries()[1]).unwrap();
        assert_eq!(side.tap(b"a").unwrap().len(), 2);
        a.sealed(&log.entries()[2]).unwrap();
        assert!(side.tap(b"a").unwrap().is_empty());
    }

    /// Review 3, finding 8: what is laid is what the coordinator took.
    #[test]
    fn a_message_that_is_not_the_one_taken_is_not_laid() {
        let from = dir("laid-from");
        let mut a = SpoolEndpoint::open(&from.0, b"a").unwrap();
        let messages = [&b"one"[..], b"two", b"done"];
        messages.iter().for_each(|m| a.send(m).unwrap());
        let took = messages.map(sha256);
        let place = Place {
            sent: took[..2].to_vec(),
            ..Place::default()
        };
        let lay = |took: &[Digest32]| {
            let to = dir("laid-to");
            lay(&from.0, &to.0, b"a", Some(&place), took).map_err(|e| e.to_string())?;
            Ok::<_, String>(fs::read_dir(to.0.join("a/up")).unwrap().count())
        };
        assert_eq!(lay(&took), Ok(3));
        let file = |n: usize| from.0.join("a/up").join(file_name(n as u64, &took[n - 1]));
        // Another at its place, and none.
        for n in [3, 2, 1] {
            fs::remove_file(file(n)).unwrap();
            let other = from.0.join("a/up").join(file_name(n as u64, &sha256(b"x")));
            fs::write(&other, b"x").unwrap();
            let said = format!("agent=a, dir={}", from.0.join("a/up").display());
            for _ in 0..2 {
                let e = lay(&took).unwrap_err();
                assert!(
                    e.contains(&said) && e.contains(&format!("message={n}")),
                    "{e}"
                );
                fs::remove_file(&other).ok();
            }
            // One the coordinator never took may be missing.
            assert_eq!(lay(&took[..n - 1]), Ok(n - 1));
        }
    }

    /// Review 3, finding 1, with a real limit: this test runs itself again as
    /// a process that may open 32 files, and opens them all.
    #[test]
    fn a_process_with_no_descriptor_left_says_so_and_nothing_of_the_agent() {
        const CHILD: &str = "OM_COORD_TEST_FEW_DESCRIPTORS";
        if std::env::var_os(CHILD).is_none() {
            let name =
                "spool::tests::a_process_with_no_descriptor_left_says_so_and_nothing_of_the_agent";
            let run = "ulimit -n 32 && exec \"$0\" --exact \"$1\" --test-threads 1";
            let o = std::process::Command::new("sh")
                .args(["-c", run])
                .arg(std::env::current_exe().unwrap())
                .arg(name)
                .env(CHILD, "1")
                .output()
                .unwrap();
            let said = String::from_utf8_lossy(&o.stdout);
            assert!(o.status.success() && said.contains("1 passed"), "{said}");
            return;
        }
        fn none_left() -> Vec<fs::File> {
            std::iter::from_fn(|| fs::File::open("/dev/null").ok()).collect()
        }
        let ours = |f: Fault| {
            assert!(matches!(f, Fault::Ours(_)), "{f}");
            let said = OmError::from(f).to_string();
            assert!(
                said.starts_with(super::super::coordinator::FELL_SHORT),
                "{said}"
            );
        };
        let root = dir("few");
        let mut side = SpoolCoordinator::open(&root.0, &agents()).unwrap();
        let mut a = SpoolEndpoint::open(&root.0, b"a").unwrap();
        let whole = chain(1);
        a.send(b"one").unwrap();
        let mut old = Queue::open_empty(root.0.join("b/tap"), usize::MAX, "test").unwrap();
        for e in whole.entries() {
            a.sealed(e).unwrap();
            old.write(&tap_frame(e)).unwrap();
        }
        let log = having_read(&whole, 3);
        let journal = root.0.join("coord.log");
        let mut torn = log.encode();
        torn.extend_from_slice(&[9, 0, 0]);
        fs::write(&journal, &torn).unwrap();

        let look = |log: &CoordLog| {
            let held = none_left();
            let read = read_recorded_tap(&root.0, b"a", log);
            drop(held);
            Ok(read?)
        };
        // Refused before a byte of the journal is cut or written.
        let e = super::super::log::Journal::recover_with(&journal, look).unwrap_err();
        assert!(e.to_string().contains("tap.log"), "{e}");
        assert_eq!(fs::read(&journal).unwrap(), torn);
        assert_eq!(fs::read_dir(&root.0).unwrap().count(), 3);

        let mut held = none_left();
        ours(read_recorded_tap(&root.0, b"a", &log).unwrap_err());
        ours(read_tap_to(&root.0, b"b", None).unwrap_err());
        for _ in 0..2 {
            ours(side.take_up(b"a").unwrap_err());
            ours(side.tap(b"a").unwrap_err());
        }
        let positions = [position(b"a", 0), position(b"b", 0)];
        let e = SpoolCoordinator::reopen(&root.0, &positions).err().unwrap();
        assert!(e.to_string().contains("cannot list"), "{e}");
        // Asked again until it can be answered.
        let mut asked = 0;
        let read = super::super::coordinator::patiently(|| {
            asked += 1;
            if asked == 3 {
                held.clear();
            }
            read_recorded_tap(&root.0, b"a", &log)
        });
        assert_eq!((read.unwrap().chain.unwrap().len(), asked), (3, 3));
        assert_eq!(side.take_up(b"a").unwrap(), [b"one"]);
        assert_eq!(side.tap(b"a").unwrap().len(), 3);
        // What is truly gone is answered at once.
        fs::remove_file(root.0.join("a/tap.log")).unwrap();
        let mut asked = 0;
        let read = super::super::coordinator::patiently(|| {
            asked += 1;
            read_recorded_tap(&root.0, b"a", &log)
        });
        assert!(matches!(read, Err(Fault::Theirs(_))) && asked == 1);
    }
}
