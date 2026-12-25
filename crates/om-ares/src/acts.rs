//! `ARES_ROOT/edge.log`: what was done at the edge, one chained entry per act
//! (packet EDGE-2, ONE_MIND.md §3.4.2.1).
//!
//! There are two acts. A closed run added to the root: it fixes the run's id,
//! its folder, the plan it ran under and the head its record had, so a folder
//! that is changed or exchanged later is no longer that run. And a run
//! replayed: who asked, which run, the verdict and the digest of the answer.
//!
//! ```text
//! header  "om-ares-edge-acts" u16 version
//! frame   u32 len | body | SHA-256("om-ares-edge-act-v1" body)
//! body    u64 seq (from 0) | prev:32 | kind:u8 | principal:32
//!         | u8 len, name | run:32 | what the kind has
//! kind 1  added     head:32 | plan:32 | u8 len, folder
//! kind 2  replayed  verdict:u8 (1 pass, 2 fail, 3 not run) | answer:32
//! ```
//!
//! Little-endian. `prev` is the frame before, the header's digest for the
//! first. `principal` is the digest of the credential the principals file
//! gives for `name`. Who added a run is what the person at the keyboard said
//! (`--as`): nobody showed a token, so it is claimed and not proven. Who asked
//! for a replay showed theirs at the gate. Whoever may write the root may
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
const ADDED: u8 = 1;
const REPLAYED: u8 = 2;
/// The longest name of a run's folder.
pub const MAX_FOLDER_BYTES: usize = 128;
/// What every body has, and the least a kind adds to it.
const COMMON: usize = 8 + 32 + 1 + 32 + 1 + 32;
const MIN_BODY: usize = COMMON + 1 + 32;
/// A text's length is one byte.
const MAX_BODY: usize = COMMON + 32 + 32 + 1 + 2 * u8::MAX as usize;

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

#[derive(Clone, Debug, PartialEq, Eq)]
enum Act {
    Added(Added),
    Replayed(Replayed),
}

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
        _ => return Err("an unknown kind"),
    };
    if !c.0.is_empty() {
        return Err("bytes after its end");
    }
    Ok(act)
}

#[derive(Debug)]
struct Read {
    added: Vec<Added>,
    replayed: Vec<Replayed>,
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
        head: sha(&[&header()]),
        whole: HEADER,
    };
    loop {
        let rest = &bytes[read.whole..];
        let Some(len) = rest.first_chunk::<4>() else {
            return Ok(read);
        };
        let len = u32::from_le_bytes(*len) as usize;
        let seq = read.next();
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
        match decode(body, seq, &read.head).map_err(fault)? {
            Act::Added(act) => {
                let same = |a: &Added| a.folder == act.folder || a.head == act.head;
                if read.added.iter().any(same) {
                    return Err(fault("a run that was added before"));
                }
                read.added.push(act);
            }
            Act::Replayed(act) => {
                if !read.added.iter().any(|a| a.run == act.run) {
                    return Err(fault("a replay of a run that was not added before it"));
                }
                read.replayed.push(act);
            }
        }
        read.head = digest;
        read.whole += 4 + len + 32;
    }
}

impl Read {
    /// The seq of the next entry.
    fn next(&self) -> u64 {
        (self.added.len() + self.replayed.len()) as u64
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

    pub fn torn(&self) -> usize {
        self.torn
    }

    /// The seq the next act gets, or why there is none.
    pub fn next(&self) -> Result<u64, String> {
        match self.broken {
            false => Ok(self.read.next()),
            true => Err(at(
                "an entry could not be written before",
                "no act is taken",
            )),
        }
    }

    /// Whether `run` can still be added: neither its folder nor its record
    /// is there already.
    pub fn is_new(&self, folder: &str, head: &Digest) -> Result<(), String> {
        match self
            .read
            .added
            .iter()
            .find(|a| a.folder == folder || a.head == *head)
        {
            None => Ok(()),
            Some(a) => Err(at(
                "this run, or another in its folder, was added before",
                format!("run={}, folder={}", Digest(a.run.0), a.folder),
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
        self.append(&Act::Added(act.clone()))?;
        self.read.added.push(act.clone());
        Ok(act)
    }

    /// Writes down that a run of the root was replayed, and syncs it. Its seq
    /// is the caller's, from [`Acts::next`], because the answer whose digest
    /// it holds says it too.
    pub fn replayed(&mut self, act: Replayed) -> Result<(), String> {
        if act.seq != self.next()? || !self.read.added.iter().any(|a| a.run == act.run) {
            return Err(at("a replay out of its place", format!("seq={}", act.seq)));
        }
        self.append(&Act::Replayed(act.clone()))?;
        self.read.replayed.push(act);
        Ok(())
    }

    /// Takes the log's writer away, so that the next append fails.
    #[cfg(test)]
    pub(crate) fn unwritable(&mut self, path: &Path) {
        self.file = File::open(path).unwrap();
    }

    fn append(&mut self, act: &Act) -> Result<(), String> {
        let body = encode(act, &self.read.head);
        let digest = sha(&[DOMAIN, &body]);
        let frame = [&(body.len() as u32).to_le_bytes()[..], &body, &digest].concat();
        self.broken = true;
        self.file
            .write_all(&frame)
            .and_then(|()| self.file.sync_all())
            .map_err(|e| at("cannot write the entry", e))?;
        self.broken = false;
        self.read.head = digest;
        self.read.whole += frame.len();
        Ok(())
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
                        r.next() < 3 && r.added == all[..r.added.len()],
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
            for other in [0, 3] {
                kind[40] = other;
                assert_eq!(decode(&kind, 0, &genesis), Err("an unknown kind"));
            }
        }
        // A whole log whose one entry replays a run nobody added.
        let body = encode(&Act::Replayed(replay(0, act.run)), &genesis);
        let len = (body.len() as u32).to_le_bytes();
        let log = [&header(), &len[..], &body, &sha(&[DOMAIN, &body])].concat();
        assert!(verify(&log).unwrap_err().contains("not added before it"));
        let mut verdict = body;
        let at = verdict.len() - 33;
        verdict[at] = 4;
        assert_eq!(decode(&verdict, 0, &genesis), Err("an unknown verdict"));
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
        drop(serving);
        Acts::open(&p).unwrap();
        #[cfg(unix)]
        {
            let link = p.with_file_name("link.log");
            std::os::unix::fs::symlink(&p, &link).unwrap();
            assert!(Acts::open(&link).is_err());
        }
    }
}
