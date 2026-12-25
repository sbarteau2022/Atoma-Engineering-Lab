//! `ARES_ROOT/edge.log`: what was done at the edge, one chained entry per act
//! (packet EDGE-2, ONE_MIND.md §3.4.2.1).
//!
//! Today there is one act, a closed run added to the root. It fixes the run's
//! id, its folder, the plan it ran under and the head its record had, so a
//! folder that is changed or exchanged later is no longer that run.
//!
//! ```text
//! header  "om-ares-edge-acts" u16 version
//! frame   u32 len | body | SHA-256("om-ares-edge-act-v1" body)
//! body    u64 seq (from 0) | prev:32 | kind:u8 (1 added) | principal:32
//!         | u8 len, name | run:32 | head:32 | plan:32 | u8 len, folder
//! ```
//!
//! Little-endian. `prev` is the frame before, the header's digest for the
//! first. `principal` is the digest of the credential the principals file
//! gives for `name`. The name is what the person at the keyboard said
//! (`--as`): nobody showed a token, so it is claimed and not proven. Whoever
//! may write the root may write this file whole again; it is not signed.
//!
//! Provenance: written in this repository (packet EDGE-2, 2026-12-25). No
//! source file is carried.

use std::fs::{File, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};

use om_gate::{CredentialDigest, Principal, Role};

use crate::sha256 as sha;
use crate::view::{Digest, RunId};

const MAGIC: &[u8] = b"om-ares-edge-acts";
const VERSION: u16 = 1;
const HEADER: usize = MAGIC.len() + 2;
const DOMAIN: &[u8] = b"om-ares-edge-act-v1";
const RUN_DOMAIN: &[u8] = b"om-ares-run-v1";
const ADDED: u8 = 1;
/// The longest name of a run's folder.
pub const MAX_FOLDER_BYTES: usize = 128;
const FIXED: usize = 8 + 32 + 1 + 32 + 1 + 32 + 32 + 32 + 1;
/// A text's length is one byte.
const MAX_BODY: usize = FIXED + 2 * u8::MAX as usize;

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

/// What [`Acts::append`] is told; the rest of an entry follows from its place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewRun {
    pub principal: Digest,
    pub name: String,
    pub head: Digest,
    pub plan: Digest,
    pub folder: String,
}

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

fn encode(a: &Added, prev: &[u8; 32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(MAX_BODY);
    b.extend_from_slice(&a.seq.to_le_bytes());
    b.extend_from_slice(prev);
    b.push(ADDED);
    b.extend_from_slice(&a.principal.0);
    b.push(a.name.len() as u8);
    b.extend_from_slice(a.name.as_bytes());
    for d in [&a.run.0, &a.head.0, &a.plan.0] {
        b.extend_from_slice(d);
    }
    b.push(a.folder.len() as u8);
    b.extend_from_slice(a.folder.as_bytes());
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

fn decode(body: &[u8], seq: u64, prev: &[u8; 32]) -> Result<Added, &'static str> {
    let mut c = Cut(body);
    if c.take(8)? != seq.to_le_bytes() {
        return Err("its seq is not the next");
    }
    if c.digest()? != *prev {
        return Err("prev is not the entry before it");
    }
    if c.take(1)? != [ADDED] {
        return Err("an unknown kind");
    }
    let principal = Digest(c.digest()?);
    let name = c.text()?;
    let run = RunId(c.digest()?);
    let head = Digest(c.digest()?);
    let plan = Digest(c.digest()?);
    let folder = c.text()?;
    if !c.0.is_empty() {
        return Err("bytes after its end");
    }
    if !plain_principal(&name) || !plain_folder(&folder) {
        return Err("a name that no writer gives");
    }
    if run != run_id(seq, &principal, &plan, &head) {
        return Err("the run's id is not the one its entry gives");
    }
    Ok(Added {
        seq,
        principal,
        name,
        run,
        head,
        plan,
        folder,
    })
}

struct Read {
    all: Vec<Added>,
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
    let (mut all, mut head, mut whole) = (Vec::<Added>::new(), sha(&[&header()]), HEADER);
    loop {
        let rest = &bytes[whole..];
        let done = |all, head| Ok(Read { all, head, whole });
        let Some(len) = rest.first_chunk::<4>() else {
            return done(all, head);
        };
        let len = u32::from_le_bytes(*len) as usize;
        let seq = all.len() as u64;
        let fault = |what: &str| at(what, format!("entry={seq}, offset={whole}"));
        if !(FIXED..=MAX_BODY).contains(&len) {
            return Err(fault("an entry of a length none has"));
        }
        let Some(frame) = rest.get(4..4 + len + 32) else {
            return done(all, head);
        };
        let (body, named) = frame.split_at(len);
        let digest = sha(&[DOMAIN, body]);
        if digest != named {
            return Err(fault("the entry's digest does not match it"));
        }
        let act = decode(body, seq, &head).map_err(fault)?;
        if all
            .iter()
            .any(|a| a.folder == act.folder || a.head == act.head)
        {
            return Err(fault("a run that was added before"));
        }
        all.push(act);
        head = digest;
        whole += 4 + len + 32;
    }
}

/// The acts of one root, read and held: while this lives no other process
/// adds to them.
#[derive(Debug)]
pub struct Acts {
    path: PathBuf,
    /// Its lock is what is held. `None`: nothing was ever added.
    file: Option<File>,
    all: Vec<Added>,
    head: [u8; 32],
    /// Bytes of a frame cut short at the end, which no reader shows.
    torn: usize,
    whole: usize,
}

impl Acts {
    /// The acts in `path`, for reading. A frame cut short is passed over and
    /// counted ([`Acts::torn`]): the command that wrote it never said it was
    /// done. No file is a root nothing was added to.
    pub fn read(path: &Path) -> Result<Acts, String> {
        match std::fs::symlink_metadata(path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Acts {
                    path: path.to_path_buf(),
                    file: None,
                    all: Vec::new(),
                    head: sha(&[&header()]),
                    torn: 0,
                    whole: 0,
                })
            }
            _ => om_private::own(path)?,
        }
        let file = File::open(path).map_err(|e| at("cannot open the log", e))?;
        let held = file.try_lock_shared();
        Acts::held(path, file, held)
    }

    /// The acts in `path`, made when it is not there, to add to. What an
    /// earlier writer left unfinished is cut off, and [`Acts::torn`] says how
    /// much that was.
    pub fn open(path: &Path) -> Result<Acts, String> {
        let (mut file, _) = om_private::append_own(path)?;
        let held = file.try_lock();
        let len = || file.metadata().map(|m| m.len());
        if held.is_ok() && len().map_err(|e| at("cannot read the log's size", e))? == 0 {
            file.write_all(&header())
                .and_then(|()| file.sync_all())
                .and_then(|()| File::open(path.parent().unwrap_or(Path::new(".")))?.sync_all())
                .map_err(|e| at("cannot write the log's header", e))?;
        }
        let acts = Acts::held(path, file, held)?;
        if acts.torn > 0 {
            let file = acts.file.as_ref().expect("just opened");
            file.set_len(acts.whole as u64)
                .and_then(|()| file.sync_all())
                .map_err(|e| at("cannot cut an unfinished entry", e))?;
        }
        Ok(acts)
    }

    fn held(path: &Path, file: File, lock: Result<(), TryLockError>) -> Result<Acts, String> {
        lock.map_err(|e| match e {
            TryLockError::WouldBlock => at(
                "another om-ares holds the log; one that serves it must stop before a run is added",
                format!("file={}", path.display()),
            ),
            TryLockError::Error(e) => at("cannot lock the log", e),
        })?;
        // Read under the lock: what is checked is what is added to.
        let bytes = std::fs::read(path).map_err(|e| at("cannot read the log", e))?;
        let read = verify(&bytes)?;
        Ok(Acts {
            path: path.to_path_buf(),
            file: Some(file),
            all: read.all,
            head: read.head,
            torn: bytes.len() - read.whole,
            whole: read.whole,
        })
    }

    pub fn all(&self) -> &[Added] {
        &self.all
    }

    pub fn torn(&self) -> usize {
        self.torn
    }

    /// Whether `run` can still be added: neither its folder nor its record
    /// is there already.
    pub fn is_new(&self, folder: &str, head: &Digest) -> Result<(), String> {
        match self
            .all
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

    /// Adds a run and syncs it. An error leaves these acts unusable for
    /// another: the file may end in part of an entry, which the next open
    /// cuts.
    pub fn append(mut self, new: NewRun) -> Result<Added, String> {
        self.is_new(&new.folder, &new.head)?;
        if !plain_principal(&new.name) || !plain_folder(&new.folder) {
            return Err(at("a name the log does not take", "field=name or folder"));
        }
        let seq = self.all.len() as u64;
        let act = Added {
            seq,
            run: run_id(seq, &new.principal, &new.plan, &new.head),
            principal: new.principal,
            name: new.name,
            head: new.head,
            plan: new.plan,
            folder: new.folder,
        };
        let body = encode(&act, &self.head);
        let len = (body.len() as u32).to_le_bytes();
        let frame = [&len[..], &body, &sha(&[DOMAIN, &body])].concat();
        let Some(file) = &mut self.file else {
            return Err(at("the log was opened for reading", self.path.display()));
        };
        file.write_all(&frame)
            .and_then(|()| file.sync_all())
            .map_err(|e| at("cannot write the entry", e))?;
        Ok(act)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn two(tag: &str) -> (PathBuf, Vec<Added>) {
        let p = log(tag);
        let all = [1, 2].map(|n| Acts::open(&p).unwrap().append(new(n)).unwrap());
        (p, all.to_vec())
    }

    #[test]
    fn what_was_added_is_read_back_and_a_run_is_added_once() {
        let (p, all) = two("back");
        assert_eq!(Acts::read(&p).unwrap().all(), all);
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
            let e = Acts::open(&p).unwrap().append(again).unwrap_err();
            assert!(e.contains("added before"), "{e}");
        }
        let none = Acts::read(&log("none")).unwrap();
        assert_eq!((none.all().len(), none.torn()), (0, 0));
    }

    /// Every bit of the file is under a digest, a length, or the header.
    #[test]
    fn a_changed_bit_is_refused_or_shows_fewer_runs() {
        let (p, all) = two("bits");
        let whole = std::fs::read(&p).unwrap();
        for at in 0..whole.len() {
            for bit in 0..8 {
                let mut bad = whole.clone();
                bad[at] ^= 1 << bit;
                if let Ok(r) = verify(&bad) {
                    assert!(r.all.len() < 2 && r.all == all[..r.all.len()], "{at}.{bit}");
                    assert!(r.whole < bad.len(), "{at}.{bit}: nothing says it was cut");
                }
            }
        }
        // The first entry taken out, and the two exchanged.
        let first = whole[HEADER..].first_chunk::<4>().unwrap();
        let end = HEADER + 4 + u32::from_le_bytes(*first) as usize + 32;
        let (h, a, b) = (&whole[..HEADER], &whole[HEADER..end], &whole[end..]);
        for bad in [[h, b].concat(), [h, b, a].concat(), [h, a, a].concat()] {
            assert!(verify(&bad).is_err());
        }
    }

    /// An entry whose digests are all right and whose words no writer gives.
    #[test]
    fn a_forged_entry_is_refused_by_what_it_says() {
        let p = log("forged");
        let act = Acts::open(&p).unwrap().append(new(1)).unwrap();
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
            let e = decode(&encode(&bad, &genesis), 0, &genesis).unwrap_err();
            assert!(e.contains(words), "{e}");
        }
        let mut kind = encode(&act, &genesis);
        assert_eq!(decode(&kind, 0, &genesis).unwrap(), act);
        assert!(decode(&[&kind[..], &[0]].concat(), 0, &genesis).is_err());
        kind[40] = 2;
        assert!(decode(&kind, 0, &genesis).is_err());
    }

    #[test]
    fn an_entry_cut_short_is_not_shown_and_the_next_open_cuts_it_off() {
        let (p, all) = two("torn");
        let whole = std::fs::read(&p).unwrap();
        std::fs::write(&p, &whole[..whole.len() - 1]).unwrap();
        let read = Acts::read(&p).unwrap();
        assert_eq!(read.all(), &all[..1]);
        assert!(read.torn() > 0);
        drop(read);
        let open = Acts::open(&p).unwrap();
        assert!(open.torn() > 0);
        assert_eq!(open.append(new(2)).unwrap(), all[1]);
        assert_eq!(std::fs::read(&p).unwrap(), whole);
    }

    #[test]
    fn while_one_serves_none_adds_and_a_link_is_not_followed() {
        let (p, _) = two("lock");
        let serving = Acts::read(&p).unwrap();
        let also = Acts::read(&p).unwrap();
        assert!(Acts::open(&p).unwrap_err().contains("another om-ares"));
        drop((serving, also));
        Acts::open(&p).unwrap();
        #[cfg(unix)]
        {
            let link = p.with_file_name("link.log");
            std::os::unix::fs::symlink(&p, &link).unwrap();
            assert!(Acts::read(&link).is_err() && Acts::open(&link).is_err());
        }
    }
}
