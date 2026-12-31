//! The files of a run as they stood before each model call (`om-loop
//! --keep-steps`), and a tree put back from them.
//!
//! Provenance: written in this repository (packet STEP, 2026-12-25,
//! ONE_MIND.md §8.4.66). No source file is carried.
//!
//! The loop's chain holds what was asked, answered and done, and not the
//! files. A call may have changed them in ways that running it again would
//! not repeat, so they are kept: before every model call, and once more at
//! the end, the run's `work` and the jail's `shell-tmp` are read. Each file's
//! contents are in `steps/` once, under their SHA-256; so is each folder's
//! listing ([`encode`]). `steps.log` has one line for each reading:
//!
//! ```text
//! om-loop steps v1 PLAN
//! call N work TREE LISTING tmp TREE LISTING LINK
//! call N lacking WHY LINK
//! end ... LINK
//! ```
//!
//! TREE is the tree digest of [`crate::tree`], `-` when the folder is not
//! there. LINK is SHA-256 of the line before's link (the first line's own
//! digest for the first) and this line up to its last space. The log stands
//! beside the chain and is not in it: neither the plan nor any entry says that
//! steps were kept. Nothing the run starts is told of it, and the shell's jail
//! does not reach it.
//!
//! A folder that cannot be carried (a socket in it, a file longer than
//! [`MAX_FILE`], one still being written after [`TRIES`] readings) is a `lacking` line. A reading that
//! cannot be written down ends the run at that model call, by name.
//!
//! A file is read again unless its length, permissions, modification time and
//! change time are those of the reading before, and the change time is older
//! than that reading by [`SETTLED`]. A command can set a file's modification
//! time and not its change time. A process that outlives its command and
//! writes through a shared memory map changes neither, and is not seen.

use crate::tree::{self, Fault, Node, Tree};
use om_harness::ir::harness_loop::{ModelReply, ModelRequest};
use om_harness::store::{DeliverableStore, DirStore};
use om_harness::{sha256, ModelError, ModelPort};
use om_ir::digest::{unhex, Digest32};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The log's name in a run's folder.
pub const FILE_STEPS: &str = "steps.log";
/// The name of the directory of contents and listings.
pub const DIR_STEPS: &str = "steps";
/// The folders kept, by the word of the log and the name in a run's folder.
pub const FOLDERS: [(&str, &str); 2] = [("work", "work"), ("tmp", "shell-tmp")];
/// How often a folder that changes while it is read is read.
pub const TRIES: u32 = 5;
/// How much older than a reading a change must be to be seen by it for sure.
pub const SETTLED: Duration = Duration::from_secs(1);

/// The longest file that is kept: a file is read into memory whole.
pub const MAX_FILE: u64 = 512 << 20;

const SCHEME: &str = "om-loop steps v1";

fn link(prev: Digest32, line: &str) -> Digest32 {
    sha256(format!("{prev} {line}").as_bytes())
}

/// The first file under `dir` that is longer than [`MAX_FILE`], by its length
/// alone. A folder that cannot be listed is left to the reading to name.
fn too_long(dir: &Path) -> Result<Option<String>, Fault> {
    let bad = |e: std::io::Error| {
        let what = format!("cannot list {}: {e}", dir.display());
        match e.kind() {
            ErrorKind::NotFound => Fault::Moved(what),
            _ => Fault::Io(what),
        }
    };
    let names = match fs::read_dir(dir) {
        Err(e) if e.kind() == ErrorKind::PermissionDenied => return Ok(None),
        names => names.map_err(bad)?,
    };
    for e in names {
        let e = e.map_err(bad)?;
        let meta = e.metadata().map_err(bad)?;
        if meta.is_file() && meta.len() > MAX_FILE {
            let name = tree::one_line(e.file_name().as_encoded_bytes());
            let len = meta.len();
            return Ok(Some(format!(
                "{name} has {len} bytes, and the most that is kept of one file is {MAX_FILE}"
            )));
        }
        if meta.is_dir() {
            if let Some(what) = too_long(&e.path())? {
                return Ok(Some(what));
            }
        }
    }
    Ok(None)
}

/// What a reading saw of a folder, for the next one.
struct Seen {
    tree: Tree,
    changed: BTreeMap<Vec<u8>, (i64, i64)>,
    began: SystemTime,
}

/// Keeps the steps of a run being made.
pub struct Keeper {
    out: PathBuf,
    file: File,
    prev: Digest32,
    call: u32,
    last: [Option<Seen>; 2],
    held: BTreeSet<Digest32>,
    broken: Option<String>,
}

impl Keeper {
    /// Begins the log of the run in `out`, whose first model call is number
    /// `first` of its chain.
    pub fn create(out: &Path, plan: Digest32, first: u32) -> Result<Keeper, String> {
        let at = out.join(DIR_STEPS);
        fs::create_dir(&at).map_err(|e| format!("cannot create {}: {e}", at.display()))?;
        let path = out.join(FILE_STEPS);
        let header = format!("{SCHEME} {plan}");
        let bad = |e: std::io::Error| format!("cannot begin {}: {e}", path.display());
        let mut file = om_private::new_own(&path).map_err(bad)?;
        file.write_all(format!("{header}\n").as_bytes())
            .map_err(bad)?;
        Ok(Keeper {
            out: out.to_path_buf(),
            file,
            prev: sha256(header.as_bytes()),
            call: first,
            last: [None, None],
            held: BTreeSet::new(),
            broken: None,
        })
    }

    fn put(&mut self, bytes: &[u8]) -> Result<Digest32, String> {
        let digest = sha256(bytes);
        if self.held.contains(&digest) {
            return Ok(digest);
        }
        // Not synced: what a crash of the machine cuts short does not hash
        // to its name, and is refused when it is read.
        let path = self.out.join(DIR_STEPS).join(digest.to_string());
        let wrote = File::create_new(&path).and_then(|mut f| f.write_all(bytes));
        wrote.map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        self.held.insert(digest);
        Ok(digest)
    }

    /// Reads folder `i` and keeps what is new in it. `Ok(Err(..))` is a
    /// folder that cannot be carried.
    fn folder(&mut self, i: usize) -> Result<Result<String, String>, String> {
        let root = self.out.join(FOLDERS[i].1);
        if matches!(fs::symlink_metadata(&root), Err(e) if e.kind() == ErrorKind::NotFound) {
            return Ok(Ok("- -".to_string()));
        }
        let mut why = String::new();
        for _ in 0..TRIES {
            match self.read(i, &root)? {
                Ok(line) => return Ok(Ok(line)),
                Err(Fault::Io(what)) => return Ok(Err(what)),
                Err(Fault::Moved(what)) => why = what,
            }
        }
        Ok(Err(format!(
            "it changed during each of {TRIES} readings: {why}"
        )))
    }

    fn read(&mut self, i: usize, root: &Path) -> Result<Result<String, Fault>, String> {
        match too_long(root) {
            Ok(None) => {}
            Ok(Some(what)) => return Ok(Err(Fault::Io(what))),
            Err(fault) => return Ok(Err(fault)),
        }
        let began = SystemTime::now();
        let changed = RefCell::new(BTreeMap::new());
        let last = self.last[i].take();
        let known = |path: &[u8]| -> Option<&Node> {
            let meta = fs::symlink_metadata(tree::at(root, path)).ok()?;
            let now = (meta.ctime(), meta.ctime_nsec());
            changed.borrow_mut().insert(path.to_vec(), now);
            let last = last.as_ref()?;
            let at = UNIX_EPOCH + Duration::new(now.0.try_into().ok()?, now.1.try_into().ok()?);
            let settled = last.began.duration_since(at).is_ok_and(|d| d > SETTLED);
            let same = settled && last.changed.get(path) == Some(&now);
            last.tree.0.get(path).filter(|_| same)
        };
        let mut tree = Tree::default();
        if let Err(fault) = tree.add(root, b"", &known) {
            return Ok(Err(fault));
        }
        let digest = match tree.digest() {
            Ok(digest) => digest,
            Err(odd) => return Ok(Err(Fault::Io(odd))),
        };
        for (path, node) in &tree.0 {
            let Node::File { sha256: want, .. } = node else {
                continue;
            };
            if self.held.contains(want) {
                continue;
            }
            let at = tree::at(root, path);
            let bytes = match tree::contents(&at) {
                Ok(bytes) => bytes,
                Err(fault) => return Ok(Err(fault)),
            };
            if sha256(&bytes) != *want {
                let what = format!("{} changed while it was read", tree::one_line(path));
                return Ok(Err(Fault::Moved(what)));
            }
            self.put(&bytes)?;
        }
        let listing = self.put(&encode(&tree)?)?;
        self.last[i] = Some(Seen {
            tree,
            changed: changed.into_inner(),
            began,
        });
        Ok(Ok(format!("{digest} {listing}")))
    }

    fn line(&mut self, line: &str) -> Result<(), String> {
        let next = link(self.prev, line);
        self.file
            .write_all(format!("{line} {next}\n").as_bytes())
            .map_err(|e| format!("cannot write {FILE_STEPS}: {e}"))?;
        self.prev = next;
        Ok(())
    }

    fn keep_as(&mut self, name: &str) -> Result<(), String> {
        if let Some(why) = &self.broken {
            return Err(why.clone());
        }
        let done = (|| {
            let mut line = name.to_string();
            for (i, (word, dir)) in FOLDERS.iter().enumerate() {
                match self.folder(i)? {
                    Ok(had) => line.push_str(&format!(" {word} {had}")),
                    Err(why) => {
                        let why = tree::one_line(why.as_bytes());
                        return self.line(&format!("{name} lacking {dir}: {why}"));
                    }
                }
            }
            self.line(&line)
        })();
        if let Err(why) = &done {
            self.broken = Some(why.clone());
        }
        done
    }

    /// Keeps the folders as they are now, before the next model call.
    pub fn keep(&mut self) -> Result<(), String> {
        self.keep_as(&format!("call {}", self.call))?;
        self.call += 1;
        Ok(())
    }

    /// Takes `call` over from the record of the run this one is from.
    pub fn adopt(&mut self, from: &Steps, call: u32) -> Result<(), String> {
        let mut line = format!("call {call}");
        let step = match from.at(call) {
            Ok(step) => step,
            Err(why) => return self.line(&format!("{line} lacking {why}")),
        };
        for ((word, _), folder) in FOLDERS.iter().zip(&step.folders) {
            let Some((digest, listing)) = folder else {
                line.push_str(&format!(" {word} - -"));
                continue;
            };
            let bytes = from.get(listing)?;
            for node in decode(&bytes)?.0.values() {
                if let Node::File { sha256, .. } = node {
                    self.put(&from.get(sha256)?)?;
                }
            }
            line.push_str(&format!(" {word} {digest} {}", self.put(&bytes)?));
        }
        self.line(&line)
    }

    /// Keeps the folders as the run left them and ends the log. The answer
    /// is the last link.
    pub fn close(&mut self) -> Result<Digest32, String> {
        self.keep_as("end")?;
        self.file
            .sync_all()
            .map_err(|e| format!("cannot sync {FILE_STEPS}: {e}"))?;
        Ok(self.prev)
    }
}

/// A model port whose every call is preceded by a reading of the files.
pub struct Kept<'a> {
    pub port: &'a mut dyn ModelPort,
    pub steps: Option<&'a mut Keeper>,
}

impl ModelPort for Kept<'_> {
    fn identity(&self) -> Digest32 {
        self.port.identity()
    }

    fn context_window(&self) -> Option<u32> {
        self.port.context_window()
    }

    fn complete(&mut self, request: &ModelRequest, wall: u64) -> Result<ModelReply, ModelError> {
        if let Some(Err(why)) = self.steps.as_mut().map(|s| s.keep()) {
            return Err(ModelError::new(
                om_harness::ir::harness_loop::ModelFailureKind::Unrenderable,
                format!("the run's files can no longer be kept, so it asks no more: {why}"),
            ));
        }
        self.port.complete(request, wall)
    }

    fn served_id(&self) -> Option<u64> {
        self.port.served_id()
    }

    fn served_at(&self) -> Option<(Digest32, u64)> {
        self.port.served_at()
    }
}

/// One folder's listing: for each entry, ascending, `d`, `f` or `l`, the path,
/// then for a directory its permissions and time, for a file those, its
/// length and its SHA-256, for a link its target. Numbers are little-endian,
/// a path and a target are a `u32` length and bytes, and a time is its
/// seconds since 1970 (`i64`) and nanoseconds (`u32`).
pub fn encode(tree: &Tree) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let text = |out: &mut Vec<u8>, b: &[u8]| {
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    };
    let meta = |out: &mut Vec<u8>, mode: u32, mtime: SystemTime| {
        let (secs, nanos) = match mtime.duration_since(UNIX_EPOCH) {
            Ok(d) => (d.as_secs() as i64, d.subsec_nanos()),
            // Before 1970: whole seconds down, nanoseconds up from there.
            Err(e) => match (e.duration().as_secs() as i64, e.duration().subsec_nanos()) {
                (s, 0) => (-s, 0),
                (s, n) => (-s - 1, 1_000_000_000 - n),
            },
        };
        out.extend_from_slice(&mode.to_le_bytes());
        out.extend_from_slice(&secs.to_le_bytes());
        out.extend_from_slice(&nanos.to_le_bytes());
    };
    for (path, node) in &tree.0 {
        match node {
            Node::Dir { mode, mtime } => {
                out.push(b'd');
                text(&mut out, path);
                meta(&mut out, *mode, *mtime);
            }
            Node::File {
                mode,
                mtime,
                len,
                sha256,
            } => {
                out.push(b'f');
                text(&mut out, path);
                meta(&mut out, *mode, *mtime);
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&sha256.0);
            }
            Node::Link(target) => {
                out.push(b'l');
                text(&mut out, path);
                text(&mut out, target);
            }
            Node::Odd(why) => return Err(format!("{} is {why}", tree::one_line(path))),
        }
    }
    Ok(out)
}

/// Reads [`encode`]'s bytes. A path that leaves the folder, that is not below
/// a directory of the listing, or that is out of order is refused.
pub fn decode(bytes: &[u8]) -> Result<Tree, String> {
    let mut left = bytes;
    let mut take = |n: usize| -> Result<&[u8], String> {
        let (got, rest) = left
            .split_at_checked(n)
            .ok_or("a listing ends inside an entry")?;
        left = rest;
        Ok(got)
    };
    let mut tree = Tree::default();
    let mut read = 0;
    while read < bytes.len() {
        let kind = take(1)?[0];
        let word = |b: &[u8]| u32::from_le_bytes(b.try_into().expect("4 bytes"));
        let long = |b: &[u8]| u64::from_le_bytes(b.try_into().expect("8 bytes"));
        let n = word(take(4)?) as usize;
        let path = take(n)?.to_vec();
        read += 5 + n;
        let node = if kind == b'l' {
            let n = word(take(4)?) as usize;
            read += 4 + n;
            Node::Link(take(n)?.to_vec())
        } else {
            let mode = word(take(4)?);
            let (secs, nanos) = (long(take(8)?) as i64, word(take(4)?));
            read += 16;
            let whole = Duration::from_secs(secs.unsigned_abs());
            let mtime = match secs < 0 {
                true => UNIX_EPOCH.checked_sub(whole),
                false => UNIX_EPOCH.checked_add(whole),
            };
            let mtime = mtime
                .filter(|_| nanos < 1_000_000_000 && mode <= 0o7777)
                .and_then(|t| t.checked_add(Duration::from_nanos(nanos.into())))
                .ok_or("a listing has a time or permissions no file has")?;
            match kind {
                b'd' => Node::Dir { mode, mtime },
                b'f' => {
                    read += 40;
                    Node::File {
                        mode,
                        mtime,
                        len: long(take(8)?),
                        sha256: Digest32(take(32)?.try_into().expect("32 bytes")),
                    }
                }
                _ => return Err("a listing has an entry of an unknown kind".to_string()),
            }
        };
        let named = |p: &[u8]| !p.is_empty() && p != b"." && p != b".." && !p.contains(&0);
        let under = path.iter().rposition(|b| *b == b'/').map(|i| &path[..i]);
        let stands = under.is_none_or(|d| matches!(tree.0.get(d), Some(Node::Dir { .. })));
        let after = tree.0.last_key_value().is_none_or(|(k, _)| *k < path);
        if !path.split(|b| *b == b'/').all(named) || !stands || !after {
            return Err(format!(
                "a listing has the path {}, which cannot stand there",
                tree::one_line(&path)
            ));
        }
        tree.0.insert(path, node);
    }
    Ok(tree)
}

/// The folders of one reading: each one's tree digest and listing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub folders: [Option<(Digest32, Digest32)>; 2],
}

/// The steps of a finished run, read back.
pub struct Steps {
    dir: PathBuf,
    store: DirStore,
    /// By call; the reading at the end is under `u32::MAX`.
    readings: BTreeMap<u32, Result<Step, String>>,
    /// The last link.
    pub head: Digest32,
    /// Whether the log has its `end` line.
    pub ended: bool,
}

const END: u32 = u32::MAX;

impl Steps {
    /// Reads the log of the run in `dir`, which must be of the plan `plan`
    /// and hold link by link. `None` when the run kept no steps.
    pub fn read(dir: &Path, plan: Digest32) -> Result<Option<Steps>, String> {
        let path = dir.join(FILE_STEPS);
        let text = match crate::tree::read_record_text(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
        };
        let bad = |n: usize, what: &str| format!("{} line {n}: {what}", path.display());
        let mut lines = text.lines().enumerate();
        let header = format!("{SCHEME} {plan}");
        if lines.next().map(|(_, l)| l) != Some(header.as_str()) {
            return Err(bad(1, "not the steps of this run's plan"));
        }
        let (mut head, mut ended) = (sha256(header.as_bytes()), false);
        let mut readings = BTreeMap::new();
        for (i, line) in lines {
            let n = i + 1;
            let (line, last) = line.rsplit_once(' ').ok_or_else(|| bad(n, "cut short"))?;
            head = link(head, line);
            if last != head.to_string() {
                return Err(bad(n, "its link does not hold"));
            }
            let words: Vec<&str> = line.split(' ').collect();
            let (call, rest) = match words[..] {
                ["end", ..] => (END, &words[1..]),
                ["call", c, ..] => (c.parse().map_err(|_| bad(n, "no call"))?, &words[2..]),
                _ => return Err(bad(n, "an unknown reading")),
            };
            let digest = |w: &str| match w {
                "-" => Ok(None),
                w => unhex(w)
                    .map(|d| Some(Digest32(d)))
                    .ok_or(bad(n, "no digest")),
            };
            let reading = match rest {
                ["lacking", why @ ..] => Err(why.join(" ")),
                ["work", a, b, "tmp", c, d] => Ok(Step {
                    folders: [digest(a)?.zip(digest(b)?), digest(c)?.zip(digest(d)?)],
                }),
                _ => return Err(bad(n, "an unknown reading")),
            };
            if ended || readings.insert(call, reading).is_some() {
                return Err(bad(n, "a reading out of its place"));
            }
            ended = call == END;
        }
        // Opening a store makes it, and a run is only read.
        let kept = dir.join(DIR_STEPS);
        if !kept.is_dir() {
            return Err(format!(
                "{} is gone, which {FILE_STEPS} needs",
                kept.display()
            ));
        }
        Ok(Some(Steps {
            store: DirStore::open(kept).map_err(|e| e.to_string())?,
            dir: dir.to_path_buf(),
            readings,
            head,
            ended,
        }))
    }

    /// The reading before model call `call` of the chain.
    pub fn at(&self, call: u32) -> Result<&Step, String> {
        match self.readings.get(&call) {
            Some(Ok(step)) => Ok(step),
            Some(Err(why)) => Err(format!(
                "the files before model call {call} could not be kept: {why}"
            )),
            None => Err(format!(
                "{} has no reading before model call {call}",
                self.dir.join(FILE_STEPS).display()
            )),
        }
    }

    fn get(&self, digest: &Digest32) -> Result<Vec<u8>, String> {
        let had = self.store.get(digest).map_err(|e| e.to_string())?;
        had.ok_or_else(|| {
            format!(
                "{} does not hold {digest}, which {FILE_STEPS} names",
                self.dir.join(DIR_STEPS).display()
            )
        })
    }

    /// Puts folder `i` of `step` at `to`, an empty directory, or finds that
    /// what is at `to` is it. The tree there is then read and its digest held
    /// to the log's. A file is not given back its set-user, set-group and
    /// sticky bits, which the digest does not hold: it would run as whoever
    /// opens the run.
    pub fn put_back(&self, step: &Step, i: usize, to: &Path) -> Result<(), String> {
        let Some((digest, listing)) = &step.folders[i] else {
            return Ok(());
        };
        let to = fs::canonicalize(to).map_err(|e| format!("cannot find {}: {e}", to.display()))?;
        let there = Tree::read(&to)?;
        if there.digest().as_ref() == Ok(digest) {
            return Ok(());
        }
        if !there.0.is_empty() {
            return Err(format!(
                "{} holds files, and not the ones to put there",
                to.display()
            ));
        }
        let mut tree = decode(&self.get(listing)?)?;
        for node in tree.0.values_mut() {
            if let Node::Dir { mode, .. } | Node::File { mode, .. } = node {
                *mode &= 0o777;
            }
        }
        tree.write(&to, &|sha256| self.get(sha256).map_err(Fault::Io))?;
        let now = Tree::read(&to)?.digest()?;
        if now != *digest {
            return Err(format!(
                "{} has the tree digest {now} and not {digest} after its files were put back",
                to.display()
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn run(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("om-steps-{name}-{}", std::process::id()));
        let _ = tree::remove(&d);
        fs::create_dir_all(d.join("work")).unwrap();
        fs::canonicalize(d).unwrap()
    }

    fn back(steps: &Steps, call: u32, to: &Path) -> Tree {
        fs::create_dir(to).unwrap();
        steps.put_back(steps.at(call).unwrap(), 0, to).unwrap();
        Tree::read(to).unwrap()
    }

    #[test]
    fn each_reading_gives_the_files_back_as_they_stood() {
        let d = run("back");
        let work = d.join("work");
        fs::create_dir(work.join("a")).unwrap();
        fs::write(work.join("a/x"), "one").unwrap();
        fs::write(work.join("gone"), "").unwrap();
        fs::set_permissions(work.join("a/x"), fs::Permissions::from_mode(0o750)).unwrap();
        std::os::unix::fs::symlink("a/x", work.join("l")).unwrap();
        let old = UNIX_EPOCH - Duration::from_millis(1500);
        let f = File::options().write(true).open(work.join("a/x")).unwrap();
        f.set_modified(old).unwrap();
        let plan = sha256(b"plan");
        let mut k = Keeper::create(&d, plan, 1).unwrap();
        k.keep().unwrap();
        // The same length and the same modification time.
        fs::write(work.join("a/x"), "two").unwrap();
        f.set_modified(old).unwrap();
        fs::remove_file(work.join("gone")).unwrap();
        fs::create_dir(d.join("shell-tmp")).unwrap();
        k.keep().unwrap();
        let head = k.close().unwrap();

        let steps = Steps::read(&d, plan).unwrap().unwrap();
        assert!(steps.ended && steps.head == head);
        assert!(steps.at(1).unwrap().folders[1].is_none());
        assert!(steps.at(2).unwrap().folders[1].is_some());
        assert!(steps.at(3).unwrap_err().contains("no reading"));
        let (one, two) = (back(&steps, 1, &d.join("1")), back(&steps, 2, &d.join("2")));
        assert_eq!(fs::read(d.join("1/a/x")).unwrap(), b"one");
        assert_eq!(fs::read(d.join("2/a/x")).unwrap(), b"two");
        assert!(one.0.contains_key(b"gone".as_slice()) && !two.0.contains_key(b"gone".as_slice()));
        let meta = fs::metadata(d.join("1/a/x")).unwrap();
        assert_eq!(meta.permissions().mode() & 0o7777, 0o750);
        assert_eq!(meta.modified().unwrap(), old);
        assert_eq!(fs::read_link(d.join("1/l")).unwrap(), Path::new("a/x"));
        // What is there already is left, and other files are not written over.
        let at = steps.at(1).unwrap();
        steps.put_back(at, 0, &d.join("1")).unwrap();
        let refused = steps.put_back(at, 0, &d.join("2")).unwrap_err();
        assert!(refused.contains("holds files"), "{refused}");
        assert_eq!(fs::read(d.join("2/a/x")).unwrap(), b"two");
        tree::remove(&d).unwrap();
    }

    #[test]
    fn a_changed_log_and_changed_contents_are_refused() {
        let d = run("changed");
        fs::write(d.join("work/x"), "one").unwrap();
        let plan = sha256(b"plan");
        let mut k = Keeper::create(&d, plan, 1).unwrap();
        k.keep().unwrap();
        k.close().unwrap();
        assert!(Steps::read(&d, sha256(b"other")).is_err());
        let held = d.join(DIR_STEPS).join(sha256(b"one").to_string());
        fs::write(&held, "two").unwrap();
        let steps = Steps::read(&d, plan).unwrap().unwrap();
        fs::create_dir(d.join("1")).unwrap();
        let why = steps
            .put_back(steps.at(1).unwrap(), 0, &d.join("1"))
            .unwrap_err();
        assert!(why.contains("do not hash"), "{why}");
        let log = fs::read_to_string(d.join(FILE_STEPS)).unwrap();
        fs::write(d.join(FILE_STEPS), log.replacen("call 1", "call 2", 1)).unwrap();
        let why = Steps::read(&d, plan).err().unwrap();
        assert!(why.contains("link does not hold"), "{why}");
        tree::remove(&d).unwrap();
    }

    #[test]
    fn a_folder_that_cannot_be_carried_is_lacking_and_a_failed_write_ends_it() {
        let d = run("odd");
        let sock = std::os::unix::net::UnixListener::bind(d.join("work/s")).unwrap();
        let plan = sha256(b"plan");
        let mut k = Keeper::create(&d, plan, 1).unwrap();
        k.keep().unwrap();
        drop(sock);
        fs::remove_file(d.join("work/s")).unwrap();
        k.keep().unwrap();
        // Its length is all that is read of it.
        let long = File::create(d.join("work/long")).unwrap();
        long.set_len(MAX_FILE + 1).unwrap();
        k.keep().unwrap();
        fs::remove_file(d.join("work/long")).unwrap();
        tree::remove(&d.join(DIR_STEPS)).unwrap();
        fs::write(d.join("work/new"), "new").unwrap();
        let why = k.keep().unwrap_err();
        assert!(why.contains("cannot write"), "{why}");
        fs::remove_file(d.join("work/new")).unwrap();
        assert_eq!(k.keep().unwrap_err(), why, "the first failure stays");
        let why = Steps::read(&d, plan).err().unwrap();
        assert!(why.contains("steps is gone"), "{why}");
        assert!(!d.join(DIR_STEPS).exists(), "a read makes nothing");
        fs::create_dir(d.join(DIR_STEPS)).unwrap();
        let steps = Steps::read(&d, plan).unwrap().unwrap();
        let why = steps.at(1).unwrap_err();
        assert!(why.contains("work: s is neither"), "{why}");
        let why = steps.at(3).unwrap_err();
        assert!(why.contains("long has 536870913 bytes"), "{why}");
        assert!(steps.at(2).is_ok() && !steps.ended);
        tree::remove(&d).unwrap();
    }

    #[test]
    fn a_listing_that_leaves_its_folder_is_refused() {
        let file = |path: &[u8]| {
            let node = Node::Link(b"t".to_vec());
            encode(&Tree(BTreeMap::from([(path.to_vec(), node)]))).unwrap()
        };
        assert!(decode(&file(b"x")).is_ok());
        for path in [&b"../x"[..], b"/x", b"a//x", b"", b".", b"a/x", b"x\0"] {
            assert!(decode(&file(path)).is_err(), "{path:?}");
        }
        let two = [file(b"b"), file(b"a")].concat();
        assert!(decode(&two).unwrap_err().contains("cannot stand"));
        let whole = file(b"x");
        for cut in 1..whole.len() {
            assert!(decode(&whole[..cut]).is_err(), "{cut}");
        }
    }
}
