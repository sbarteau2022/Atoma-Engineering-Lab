//! A directory tree read into memory: what is where, its digest, a copy of
//! it, and what differs between two (packets COORD-4 and KIT-3).
//!
//! # The tree digest
//!
//! [`Tree::digest`] is SHA-256 over [`TREE_SCHEME`], one 0x00 byte, then
//! every entry in ascending order of the bytes of its relative path: `d` and
//! the path; `f`, the path, one byte that is 1 when any execute bit is set,
//! and the SHA-256 of the contents; or `l`, the path and the link's target.
//! A path and a target are a `u32` length and bytes. Times, owners and the
//! other permission bits are not in it.
//!
//! A copy keeps each file's and each directory's permission bits and
//! modification time: build tools decide by them what to build
//! again, and a copy whose files all look new or all look alike makes a check
//! judge an old binary.
//!
//! # Reading and writing where a script may still run
//!
//! A script's process that got away from its supervisor (finding H-04) can
//! still write in the directories its jail granted, and could put a link in
//! place of a directory while the harness, which has no jail, works there. So
//! a file is opened first and then, on Linux, asked where it is
//! (`/proc/self/fd`): one that is not at the path it was opened by is a
//! [`Fault::Moved`]. Writes go through the opened parent directory the same
//! way.
//!
//! Provenance: the digest and the copy are those of `task_set.rs` (packet
//! COORD-4), moved here and given times on 2026-12-24 (packet KIT-3). No
//! source file is carried.

use crate::work_run::MAX_COPY;
use om_harness::sha256;
use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fmt;
use std::fs::{self, File, Metadata, Permissions};
use std::io::{self, ErrorKind, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Hashed first in a tree digest; it names the scheme.
pub const TREE_SCHEME: &str = "om-loop tree v1";

/// What stands at one path.
#[derive(Clone, Debug)]
pub enum Node {
    Dir {
        /// The permission bits, with set-id and sticky (`st_mode & 0o7777`).
        mode: u32,
        mtime: SystemTime,
    },
    File {
        mode: u32,
        mtime: SystemTime,
        len: u64,
        sha256: Digest32,
    },
    /// A symbolic link and its target.
    Link(Vec<u8>),
    /// Something a tree cannot carry, and why.
    Odd(String),
}

impl Node {
    fn is_dir(&self) -> bool {
        matches!(self, Node::Dir { .. })
    }

    /// Whether two nodes are the same to the tree digest.
    pub fn same(&self, other: &Node) -> bool {
        match (self, other) {
            (Node::Dir { .. }, Node::Dir { .. }) => true,
            (
                Node::File { mode, sha256, .. },
                Node::File {
                    mode: m, sha256: s, ..
                },
            ) => executable(*mode) == executable(*m) && sha256 == s,
            (Node::Link(a), Node::Link(b)) => a == b,
            _ => false,
        }
    }
}

/// The directories above `path`, outermost first.
fn above(path: &[u8]) -> impl DoubleEndedIterator<Item = &[u8]> {
    let ends = (0..path.len()).filter(|i| path[*i] == b'/');
    ends.map(|i| &path[..i]).filter(|d| *d != b"..")
}

fn executable(mode: u32) -> bool {
    mode & 0o111 != 0
}

/// A tree's entries by path relative to its root.
#[derive(Clone, Debug, Default)]
pub struct Tree(pub BTreeMap<Vec<u8>, Node>);

/// Why a tree could not be read, copied or written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Something else changed it meanwhile.
    Moved(String),
    /// The machine refused, or the tree holds what cannot be carried.
    Io(String),
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Fault::Moved(what) | Fault::Io(what) => f.write_str(what),
        }
    }
}

impl From<Fault> for String {
    fn from(fault: Fault) -> String {
        fault.to_string()
    }
}

fn fault(doing: &str, path: &Path, e: std::io::Error) -> Fault {
    let what = format!("cannot {doing} {}: {e}", path.display());
    match e.kind() {
        ErrorKind::NotFound | ErrorKind::NotADirectory => Fault::Moved(what),
        _ => Fault::Io(what),
    }
}

/// Where an entry of a tree is under `root`. A path that begins with `../` is
/// beside it.
pub fn at(root: &Path, path: &[u8]) -> PathBuf {
    match (path.strip_prefix(b"../"), root.parent()) {
        (Some(beside), Some(parent)) => parent.join(OsStr::from_bytes(beside)),
        _ => root.join(OsStr::from_bytes(path)),
    }
}

/// Opens the directory or regular file at `path`, which must be there itself
/// and not by way of a link (the module text). `path` is absolute and free of
/// links up to the tree's root.
fn open(path: &Path) -> Result<File, Fault> {
    let meta = fs::symlink_metadata(path).map_err(|e| fault("open", path, e))?;
    if meta.is_symlink() {
        return Err(Fault::Moved(format!("{} is now a link", path.display())));
    }
    let file = open_as(path, &meta).map_err(|e| fault("open", path, e))?;
    #[cfg(target_os = "linux")]
    {
        let real = fs::read_link(held(&file)).map_err(|e| fault("find", path, e))?;
        if real != path {
            let (path, real) = (path.display(), real.display());
            return Err(Fault::Moved(format!("{path} is now {real}")));
        }
    }
    Ok(file)
}

/// Opens what `meta` says stands at `path`, without waiting at a pipe that
/// took its place since: a directory by a name only a directory answers to.
fn open_as(path: &Path, meta: &Metadata) -> io::Result<File> {
    match meta.is_dir() {
        true => File::open(path.join(".")),
        false => om_harness::open_to_read(path, u64::MAX),
    }
}

/// The bytes of the regular file at `path`, at most `most`: for a file a
/// command may have replaced. A link at the name is not followed, and a pipe
/// or a device is refused without waiting at it.
pub fn read_file(path: &Path, most: u64) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    om_harness::open_to_read(path, most)?
        .take(most.saturating_add(1))
        .read_to_end(&mut bytes)?;
    match bytes.len() as u64 > most {
        true => Err(io::Error::other(format!("longer than {most} bytes"))),
        false => Ok(bytes),
    }
}

#[cfg(target_os = "linux")]
fn held(file: &File) -> PathBuf {
    use std::os::fd::AsRawFd;
    PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()))
}

/// The directory an entry is in, held open, and the entry's path through it.
struct Place {
    path: PathBuf,
    #[cfg(target_os = "linux")]
    _dir: File,
}

impl Place {
    fn of(path: &Path) -> Result<Place, Fault> {
        #[cfg(target_os = "linux")]
        if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
            let dir = open(parent)?;
            return Ok(Place {
                path: held(&dir).join(name),
                _dir: dir,
            });
        }
        #[cfg(target_os = "linux")]
        return Err(Fault::Io(format!("{} has no name", path.display())));
        #[cfg(not(target_os = "linux"))]
        Ok(Place {
            path: path.to_path_buf(),
        })
    }
}

/// Most bytes of a file of a run, a dispatch, a governed record or a kit that
/// is read whole: many times the largest recorded file.
pub const MAX_RECORD: u64 = 128 << 20;

/// [`read_file`] up to [`MAX_RECORD`].
pub fn read_record(path: &Path) -> io::Result<Vec<u8>> {
    read_file(path, MAX_RECORD)
}

/// [`read_record`] of a text.
pub fn read_record_text(path: &Path) -> io::Result<String> {
    String::from_utf8(read_record(path)?).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))
}

/// [`read_record`] of the `what` at `path`, with its refusal in words.
pub fn read_what(path: &Path, what: &str) -> Result<Vec<u8>, String> {
    read_record(path).map_err(|e| format!("cannot read the {what} {}: {e}", path.display()))
}

/// [`read_what`] of a file someone names, so a link to it is followed.
pub fn read_named(path: &Path, what: &str) -> Result<Vec<u8>, String> {
    fs::canonicalize(path)
        .and_then(|p| read_record(&p))
        .map_err(|e| format!("cannot read the {what} {}: {e}", path.display()))
}

/// The contents of the regular file at `path`, which is no longer than a copy
/// of a workspace may be.
pub fn contents(path: &Path) -> Result<Vec<u8>, Fault> {
    let mut bytes = Vec::new();
    open(path)?
        .take(MAX_COPY + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| fault("read", path, e))?;
    if bytes.len() as u64 > MAX_COPY {
        let what = format!("{} is longer than {MAX_COPY} bytes", path.display());
        return Err(Fault::Io(what));
    }
    Ok(bytes)
}

/// Reads `from` in pieces into `to`: how many bytes there were, and their
/// SHA-256.
pub(crate) fn hashed(mut from: File, to: &mut dyn Write) -> io::Result<(u64, Digest32)> {
    let mut hash = Sha256::new();
    let mut piece = vec![0; 1 << 16];
    let mut len = 0;
    loop {
        match from.read(&mut piece) {
            Ok(0) => return Ok((len, Digest32(hash.finalize().into()))),
            Ok(n) => {
                hash.update(&piece[..n]);
                to.write_all(&piece[..n])?;
                len += n as u64;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

/// Puts a file of `bytes` with permissions `mode` at `path`, in place of a
/// file or link there: written beside it, then renamed. Its time is now.
pub fn put(path: &Path, bytes: &[u8], mode: u32) -> Result<(), Fault> {
    put_by(path, mode, |file| {
        file.write_all(bytes).map_err(|e| fault("write", path, e))
    })
}

/// [`put`] with the bytes written by `write`; on its fault nothing is put.
fn put_by(
    path: &Path,
    mode: u32,
    write: impl FnOnce(&mut File) -> Result<(), Fault>,
) -> Result<(), Fault> {
    let place = Place::of(path)?;
    let beside = beside(&place.path);
    let mut file = File::create_new(&beside).map_err(|e| fault("write", path, e))?;
    let done = write(&mut file).and_then(|()| {
        file.set_permissions(Permissions::from_mode(mode))
            .and_then(|()| fs::rename(&beside, &place.path))
            .map_err(|e| fault("write", path, e))
    });
    // Its own error is the one to report.
    done.inspect_err(|_| drop(fs::remove_file(&beside)))
}

/// The path a new file is written at before it is renamed to `path`: its name
/// and [`BESIDE`], and no longer than a name may be.
fn beside(path: &Path) -> PathBuf {
    let name = path.file_name().unwrap_or_default().as_bytes();
    let mut end = name.len().min(MAX_NAME - BESIDE.len());
    // Some file systems take only names that are UTF-8.
    while end < name.len() && end > 0 && name[end] & 0xC0 == 0x80 {
        end -= 1;
    }
    path.with_file_name(OsStr::from_bytes(&[&name[..end], BESIDE].concat()))
}

const BESIDE: &[u8] = b".om-loop-new";
/// Most bytes in the name of a file, on every file system we run on.
pub const MAX_NAME: usize = 255;

/// Removes the file, link or empty directory at `path`.
pub fn take_away(path: &Path, node: &Node) -> Result<(), Fault> {
    let place = Place::of(path)?;
    match node {
        Node::Dir { .. } => fs::remove_dir(&place.path),
        _ => fs::remove_file(&place.path),
    }
    .map_err(|e| fault("remove", path, e))
}

/// Makes the directory `path`.
pub fn make_dir(path: &Path) -> Result<(), Fault> {
    let place = Place::of(path)?;
    fs::create_dir(&place.path).map_err(|e| fault("create", path, e))
}

/// The bytes of the files under `dir`, by their lengths alone.
pub fn size(dir: &Path) -> Result<u64, Fault> {
    let mut sum: u64 = 0;
    lengths(dir, b"", &mut |_, len| sum = sum.saturating_add(len))?;
    Ok(sum)
}

/// Hands `each` the path (after `under`) and length of each file under `dir`.
/// What is in a directory that cannot be listed or searched is not read by a
/// tree either, and is not handed.
pub fn lengths(dir: &Path, under: &[u8], each: &mut dyn FnMut(&[u8], u64)) -> Result<(), Fault> {
    let listed = match fs::read_dir(dir) {
        Err(e) if e.kind() == ErrorKind::PermissionDenied => return Ok(()),
        listed => listed.map_err(|e| fault("list", dir, e))?,
    };
    for e in listed {
        let e = e.map_err(|e| fault("list", dir, e))?;
        let meta = match e.metadata() {
            Err(x) if x.kind() == ErrorKind::PermissionDenied => return Ok(()),
            meta => meta.map_err(|x| fault("read", &e.path(), x))?,
        };
        let path = [under, e.file_name().as_bytes()].join(&b"/"[..]);
        let path = if under.is_empty() {
            &path[1..]
        } else {
            &path[..]
        };
        match meta.is_dir() {
            true => lengths(&e.path(), path, each)?,
            false => each(path, meta.len()),
        }
    }
    Ok(())
}

impl Tree {
    /// Reads the tree under `root`.
    pub fn read(root: &Path) -> Result<Tree, Fault> {
        let mut tree = Tree::default();
        tree.add(root, b"", &|_| None)?;
        Ok(tree)
    }

    /// Adds what is in `root`, or the directory `root/under` and what is in
    /// it when `under` is not empty.
    /// `known` may give the node a path had before: a file whose length,
    /// permissions and modification time are still that node's is taken to
    /// be it and is not read.
    pub fn add<'k>(
        &mut self,
        root: &Path,
        under: &[u8],
        known: &dyn Fn(&[u8]) -> Option<&'k Node>,
    ) -> Result<(), Fault> {
        let dir = at(root, under);
        if !under.is_empty() {
            let meta = fs::symlink_metadata(&dir).map_err(|e| fault("read", &dir, e))?;
            self.0.insert(under.to_vec(), node_of(&dir, &meta, None)?);
        }
        let names = match fs::read_dir(&dir) {
            Ok(names) => names,
            Err(e) if e.kind() == ErrorKind::PermissionDenied && !under.is_empty() => {
                let why = "a directory that cannot be listed".to_string();
                self.0.insert(under.to_vec(), Node::Odd(why));
                return Ok(());
            }
            Err(e) => return Err(fault("list", &dir, e)),
        };
        for name in names {
            let name = name.map_err(|e| fault("list", &dir, e))?.file_name();
            let mut path = under.to_vec();
            if !path.is_empty() {
                path.push(b'/');
            }
            path.extend_from_slice(name.as_bytes());
            let full = at(root, &path);
            let meta = match fs::symlink_metadata(&full) {
                Err(e) if e.kind() == ErrorKind::PermissionDenied && !under.is_empty() => {
                    let why = "a directory that cannot be searched".to_string();
                    self.0.insert(under.to_vec(), Node::Odd(why));
                    return Ok(());
                }
                meta => meta.map_err(|e| fault("read", &full, e))?,
            };
            if meta.is_dir() {
                self.add(root, &path, known)?;
            } else {
                let node = node_of(&full, &meta, known(&path))?;
                self.0.insert(path, node);
            }
        }
        Ok(())
    }

    /// The tree digest (the module text). A tree that holds a thing it
    /// cannot carry has none.
    pub fn digest(&self) -> Result<Digest32, String> {
        let mut h = TREE_SCHEME.as_bytes().to_vec();
        h.push(0);
        let put = |h: &mut Vec<u8>, b: &[u8]| {
            h.extend_from_slice(&(b.len() as u32).to_le_bytes());
            h.extend_from_slice(b);
        };
        for (path, node) in &self.0 {
            match node {
                Node::Dir { .. } => {
                    h.push(b'd');
                    put(&mut h, path);
                }
                Node::File { mode, sha256, .. } => {
                    h.push(b'f');
                    put(&mut h, path);
                    h.push(u8::from(executable(*mode)));
                    h.extend_from_slice(&sha256.0);
                }
                Node::Link(target) => {
                    h.push(b'l');
                    put(&mut h, path);
                    put(&mut h, target);
                }
                Node::Odd(_) => return Err(self.odd().unwrap_or_default()),
            }
        }
        Ok(sha256(&h))
    }

    /// The first entry a tree cannot carry, named.
    pub fn odd(&self) -> Option<String> {
        self.0.iter().find_map(|(path, node)| match node {
            Node::Odd(why) => Some(format!("{} is {why}", one_line(path))),
            _ => None,
        })
    }

    /// The paths of this tree that are not at `root` as they are here,
    /// ascending. Every file that is there is read; what is there beside them
    /// is not looked at.
    pub fn changed_at(&self, root: &Path) -> Result<Vec<Vec<u8>>, Fault> {
        let mut changed: BTreeSet<&[u8]> = BTreeSet::new();
        for (path, was) in &self.0 {
            // What was in a directory that is one no more went with it.
            if above(path).any(|d| changed.contains(d)) {
                changed.insert(path);
                continue;
            }
            let full = at(root, path);
            let same = match fs::symlink_metadata(&full) {
                // Another length is a change, and the file is not read.
                Ok(meta) => match was {
                    Node::File { len, .. } if meta.is_file() && *len != meta.len() => false,
                    _ => was.same(&node_of(&full, &meta, None)?),
                },
                Err(e) => match e.kind() {
                    ErrorKind::NotFound | ErrorKind::PermissionDenied => false,
                    _ => return Err(fault("read", &full, e)),
                },
            };
            if !same {
                changed.insert(path);
            }
        }
        Ok(changed.into_iter().map(<[u8]>::to_vec).collect())
    }

    /// The paths at which `after` is not the same as this tree, ascending.
    pub fn differs<'a>(&'a self, after: &'a Tree) -> Vec<&'a [u8]> {
        let gone = self.0.keys().filter(|p| !after.0.contains_key(*p));
        let new = after
            .0
            .iter()
            .filter(|(p, n)| !self.0.get(*p).is_some_and(|was| was.same(n)))
            .map(|(p, _)| p);
        let mut paths: Vec<&[u8]> = gone.chain(new).map(Vec::as_slice).collect();
        paths.sort_unstable();
        paths
    }

    /// This tree with what `after` changed at the paths `carry` names, and
    /// nothing else; then the paths changed elsewhere, ascending. A new
    /// directory on the way to a carried entry comes with it. `Err` says why
    /// the two do not make a tree.
    pub fn with_changes(
        &self,
        after: &Tree,
        carry: &dyn Fn(&[u8]) -> bool,
    ) -> Result<(Tree, Vec<Vec<u8>>), String> {
        let mut to = self.clone();
        let mut left = Vec::new();
        for path in self.differs(after) {
            if !carry(path) {
                left.push(path.to_vec());
                continue;
            }
            let Some(node) = after.0.get(path) else {
                to.0.remove(path);
                continue;
            };
            to.0.insert(path.to_vec(), node.clone());
            for dir in above(path) {
                if !to.0.contains_key(dir) {
                    if let Some(node) = after.0.get(dir) {
                        to.0.insert(dir.to_vec(), node.clone());
                    }
                }
            }
        }
        left.retain(|path| match (to.0.get(path), after.0.get(path)) {
            (Some(a), Some(b)) => !a.same(b),
            (a, b) => a.is_some() || b.is_some(),
        });
        for path in to.0.keys() {
            let up = above(path).last();
            if up.is_some_and(|d| !matches!(to.0.get(d), Some(Node::Dir { .. }))) {
                let (path, up) = (one_line(path), one_line(up.unwrap_or_default()));
                return Err(format!(
                    "{path} needs the directory {up}, which is not one when only what is in \
                     scope is carried over"
                ));
            }
        }
        Ok((to, left))
    }

    /// Makes the tree at `root`, which is this one, into `to`, whose new
    /// files are under `from`: all of it, or on a fault nothing. New files get
    /// their permissions and the time now.
    ///
    /// `aside` is a directory to make, on the mount of `root`
    /// ([`on_one_mount`]). Every new file is in it, checked, before anything at
    /// `root` changes; from then on files are only renamed, and what was at
    /// `root` is kept in it until the end. It is there only while this runs. So
    /// if the harness is killed meanwhile, `aside/old` holds what `root` lacks,
    /// each file under the number `aside/paths` gives its path.
    pub fn turn_into(
        &self,
        to: &Tree,
        from: &Path,
        root: &Path,
        aside: &Path,
    ) -> Result<(), Fault> {
        fs::create_dir(aside).map_err(|e| fault("create", aside, e))?;
        let mut done = Vec::new();
        let Err(why) = self.put_in(to, from, root, aside, &mut done) else {
            return remove(aside);
        };
        let back = put_back(&done, root, aside);
        let (Fault::Moved(what) | Fault::Io(what)) = &why;
        if let Err(back) = back {
            return Err(Fault::Io(format!(
                "{what}; and what was changed could not be put back: {back}. What {} had before \
                 is in {}",
                root.display(),
                aside.display()
            )));
        }
        let what = format!("{what}; nothing was changed");
        Err(match why {
            Fault::Moved(_) => Fault::Moved(what),
            Fault::Io(_) => Fault::Io(what),
        })
    }

    /// [`Tree::turn_into`] up to its first fault, with what it did in `done`.
    fn put_in<'a>(
        &'a self,
        to: &'a Tree,
        from: &Path,
        root: &Path,
        aside: &Path,
        done: &mut Vec<Did<'a>>,
    ) -> Result<(), Fault> {
        let paths = self.differs(to);
        for dir in [aside.join("old"), aside.join("new")] {
            fs::create_dir(&dir).map_err(|e| fault("create", &dir, e))?;
        }
        let list = aside.join("paths");
        let named = paths.iter().enumerate();
        let named = named.map(|(i, path)| format!("{i} {}\n", one_line(path)));
        fs::write(&list, named.collect::<String>()).map_err(|e| fault("write", &list, e))?;
        let all = || paths.iter().copied().enumerate();
        for (i, path) in all() {
            if let Some(node) = to.0.get(path).filter(|n| !n.is_dir()) {
                copy_file(&at(from, path), &aside.join(format!("new/{i}")), node)?;
            }
        }
        for (i, path) in all().rev() {
            let Some(was) = self.0.get(path) else {
                continue;
            };
            let (place, old) = (at(root, path), aside.join(format!("old/{i}")));
            match was.is_dir() {
                true => take_away(&place, was)?,
                false => shift(&place, &old)?,
            }
            done.push(Did::Took(i, path, was));
        }
        for (i, path) in all() {
            let Some(is) = to.0.get(path) else {
                continue;
            };
            let place = at(root, path);
            match is.is_dir() {
                true => make_dir(&place)?,
                false => shift(&aside.join(format!("new/{i}")), &place)?,
            }
            done.push(Did::Put(path, is));
        }
        Ok(())
    }

    /// Writes the tree under `to` from its files under `from`, each file
    /// checked against the digest it was read with, with permissions and
    /// times.
    pub fn copy(&self, from: &Path, to: &Path) -> Result<(), Fault> {
        self.write_by(to, |path, node| {
            copy_file(&at(from, path), &at(to, path), node)
        })
    }

    /// [`Tree::copy`] with each file's contents from `get`, by their digest.
    pub fn write(
        &self,
        to: &Path,
        get: &dyn Fn(&Digest32) -> Result<Vec<u8>, Fault>,
    ) -> Result<(), Fault> {
        self.write_by(to, |path, node| match node {
            Node::File { mode, sha256, .. } => put(&at(to, path), &get(sha256)?, *mode),
            _ => Ok(()),
        })
    }

    fn write_by<F>(&self, to: &Path, file: F) -> Result<(), Fault>
    where
        F: Fn(&[u8], &Node) -> Result<(), Fault>,
    {
        for (path, node) in &self.0 {
            let dst = at(to, path);
            match node {
                Node::Dir { .. } => make_dir(&dst)?,
                Node::File { mtime, .. } => {
                    file(path, node)?;
                    set_mtime(&dst, *mtime)?;
                }
                Node::Link(target) => {
                    std::os::unix::fs::symlink(OsStr::from_bytes(target), &dst)
                        .map_err(|e| fault("make the link", &dst, e))?;
                }
                Node::Odd(_) => return Err(Fault::Io(self.odd().unwrap_or_default())),
            }
        }
        // Children first: an entry made in a directory moves its time.
        for (path, node) in self.0.iter().rev() {
            if let Node::Dir { mode, mtime } = node {
                let dst = at(to, path);
                set_mtime(&dst, *mtime)?;
                set_mode(&dst, *mode)?;
            }
        }
        Ok(())
    }
}

fn node_of(full: &Path, meta: &Metadata, known: Option<&Node>) -> Result<Node, Fault> {
    let mode = meta.permissions().mode() & 0o7777;
    let mtime = meta.modified().map_err(|e| fault("read", full, e))?;
    let kind = meta.file_type();
    if kind.is_dir() {
        return Ok(Node::Dir { mode, mtime });
    }
    if kind.is_symlink() {
        let target = fs::read_link(full).map_err(|e| fault("read the link", full, e))?;
        return Ok(Node::Link(target.as_os_str().as_bytes().to_vec()));
    }
    if !kind.is_file() {
        let why = "neither a directory, a regular file nor a symbolic link";
        return Ok(Node::Odd(why.to_string()));
    }
    if let Some(Node::File {
        mode: m,
        mtime: t,
        len,
        ..
    }) = known
    {
        if (*m, *t, *len) == (mode, mtime, meta.len()) {
            return Ok(known.cloned().expect("matched above"));
        }
    }
    let readable = om_harness::open_to_read(full, u64::MAX);
    if readable.is_err_and(|e| e.kind() == ErrorKind::PermissionDenied) {
        return Ok(Node::Odd("a file that cannot be read".to_string()));
    }
    let (len, sha256) = hashed(open(full)?, &mut io::sink()).map_err(|e| fault("read", full, e))?;
    Ok(Node::File {
        mode,
        mtime,
        len,
        sha256,
    })
}

/// One thing [`Tree::turn_into`] did at a path.
enum Did<'a> {
    /// Took away what was there; a file is at `old/` and the number.
    Took(usize, &'a [u8], &'a Node),
    /// Put this there.
    Put(&'a [u8], &'a Node),
}

/// Takes back what was done, last first, and then removes `aside`.
fn put_back(done: &[Did], root: &Path, aside: &Path) -> Result<(), Fault> {
    for did in done.iter().rev() {
        match did {
            Did::Put(path, is) => take_away(&at(root, path), is)?,
            Did::Took(_, path, Node::Dir { .. }) => make_dir(&at(root, path))?,
            Did::Took(i, path, _) => shift(&aside.join(format!("old/{i}")), &at(root, path))?,
        }
    }
    // Once their entries are back, those of a directory before its own.
    for did in done {
        if let Did::Took(_, path, Node::Dir { mode, mtime }) = did {
            set_mtime(&at(root, path), *mtime)?;
            set_mode(&at(root, path), *mode)?;
        }
    }
    remove(aside)
}

/// Renames a file or link to a path where nothing is.
fn shift(from: &Path, to: &Path) -> Result<(), Fault> {
    let (source, place) = (Place::of(from)?, Place::of(to)?);
    if fs::symlink_metadata(&place.path).is_ok() {
        return Err(Fault::Moved(format!("{} is there already", to.display())));
    }
    fs::rename(&source.path, &place.path).map_err(|e| fault("put a file at", to, e))
}

/// Whether a file under `from` can be renamed to one under `to`: not when they
/// are on two mounts, be it of one file system. Tried with a file that is gone
/// after, so it says nothing of a mount further down. Any other error is for
/// the rename that is meant to say.
pub fn on_one_mount(from: &Path, to: &Path) -> Result<bool, Fault> {
    let (here, there) = (from.join(PROBE), to.join(PROBE));
    if fs::symlink_metadata(&there).is_ok() {
        return Err(Fault::Moved(format!(
            "{} is there already",
            there.display()
        )));
    }
    File::create_new(&here).map_err(|e| fault("create", &here, e))?;
    let renamed = fs::rename(&here, &there);
    let at = if renamed.is_ok() { &there } else { &here };
    fs::remove_file(at).map_err(|e| fault("remove", at, e))?;
    Ok(!renamed.is_err_and(|e| e.kind() == ErrorKind::CrossesDevices))
}

const PROBE: &str = ".om-loop-probe";

/// Copies one file, which must hold the bytes `node` says, with its
/// permissions. Its time is now.
pub fn copy_file(from: &Path, to: &Path, node: &Node) -> Result<(), Fault> {
    let Node::File {
        mode, sha256: want, ..
    } = node
    else {
        let what = format!("{} is not a file to copy", from.display());
        return Err(Fault::Io(what));
    };
    let source = open(from)?;
    put_by(to, *mode, |file| {
        let (_, found) = hashed(source, file).map_err(|e| fault("copy", from, e))?;
        match found == *want {
            true => Ok(()),
            false => {
                let what = format!("{} changed while it was copied", from.display());
                Err(Fault::Moved(what))
            }
        }
    })
}

fn set_mode(path: &Path, mode: u32) -> Result<(), Fault> {
    fs::set_permissions(path, Permissions::from_mode(mode))
        .map_err(|e| fault("set the permissions of", path, e))
}

/// Works on a file with no write permission too: its owner may set times.
fn set_mtime(path: &Path, mtime: SystemTime) -> Result<(), Fault> {
    fs::symlink_metadata(path)
        .and_then(|meta| open_as(path, &meta))
        .and_then(|f| f.set_modified(mtime))
        .map_err(|e| fault("set the time of", path, e))
}

/// Removes a directory a script may have closed to its owner.
pub fn remove(dir: &Path) -> Result<(), Fault> {
    fn unlock(dir: &Path) {
        // What cannot be opened is what the removal below names.
        let _ = fs::set_permissions(dir, Permissions::from_mode(0o700));
        for e in fs::read_dir(dir).into_iter().flatten().flatten() {
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                unlock(&e.path());
            }
        }
    }
    if fs::remove_dir_all(dir).is_ok() {
        return Ok(());
    }
    unlock(dir);
    fs::remove_dir_all(dir).map_err(|e| fault("remove", dir, e))
}

/// A path as one line can hold it: a file's name may have line
/// ends in it.
pub fn one_line(path: &[u8]) -> String {
    let mut line = String::new();
    for c in String::from_utf8_lossy(path).chars() {
        match c.is_control() {
            true => line.extend(c.escape_default()),
            false => line.push(c),
        }
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("om-tree-{name}-{}", std::process::id()));
        let _ = remove(&d);
        fs::create_dir_all(&d).unwrap();
        fs::canonicalize(d).unwrap()
    }

    /// A copy has the digest, the permissions and the times of its start; a
    /// file that changed since it was read is refused.
    #[test]
    fn a_copy_is_the_tree_with_its_times() {
        let d = tmp("copy");
        let (from, to) = (d.join("from"), d.join("to"));
        fs::create_dir_all(from.join("a/b")).unwrap();
        fs::create_dir_all(from.join("empty")).unwrap();
        fs::write(from.join("a/b/run"), "echo hi\n").unwrap();
        fs::write(from.join("a-c"), "x").unwrap();
        std::os::unix::fs::symlink("a/b/run", from.join("link")).unwrap();
        set_mode(&from.join("a/b/run"), 0o555).unwrap();
        let old = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
        for p in ["a/b/run", "a-c", "a/b", "a", "empty"] {
            set_mtime(&from.join(p), old).unwrap();
        }
        let tree = Tree::read(&from).unwrap();
        assert_eq!(size(&from).unwrap(), 9 + "a/b/run".len() as u64);
        fs::create_dir(&to).unwrap();
        tree.copy(&from, &to).unwrap();
        let copy = Tree::read(&to).unwrap();
        assert_eq!(copy.digest().unwrap(), tree.digest().unwrap());
        assert!(tree.differs(&copy).is_empty());
        for node in copy.0.values() {
            match node {
                Node::Dir { mtime, .. } | Node::File { mtime, .. } => assert_eq!(*mtime, old),
                Node::Link(target) => assert_eq!(target, b"a/b/run"),
                Node::Odd(why) => panic!("{why}"),
            }
        }
        let mode = fs::metadata(to.join("a/b/run")).unwrap().permissions();
        assert_eq!(mode.mode() & 0o777, 0o555);

        fs::write(from.join("a-c"), "y").unwrap();
        fs::create_dir(d.join("late")).unwrap();
        let e = tree.copy(&from, &d.join("late")).unwrap_err();
        assert!(matches!(&e, Fault::Moved(_)), "{e}");
        assert!(e.to_string().contains("a-c changed while"), "{e}");
        remove(&d).unwrap();
    }

    /// What differs is by contents, kind and the execute bit, never by time.
    #[test]
    fn trees_differ_by_what_they_hold() {
        let d = tmp("differs");
        for p in ["same", "touched", "edited", "gone", "mode"] {
            fs::write(d.join(p), "x").unwrap();
        }
        let before = Tree::read(&d).unwrap();
        set_mtime(&d.join("touched"), SystemTime::UNIX_EPOCH).unwrap();
        fs::write(d.join("edited"), "y").unwrap();
        fs::remove_file(d.join("gone")).unwrap();
        fs::create_dir(d.join("gone")).unwrap();
        set_mode(&d.join("mode"), 0o755).unwrap();
        fs::write(d.join("new"), "").unwrap();
        let mut after = Tree::default();
        after.add(&d, b"", &|p| before.0.get(p)).unwrap();
        let paths = before.differs(&after);
        assert_eq!(paths, [&b"edited"[..], b"gone", b"mode", b"new"]);
        assert_ne!(before.digest().unwrap(), after.digest().unwrap());

        let made = std::process::Command::new("mkfifo")
            .arg(d.join("pipe"))
            .status()
            .unwrap();
        assert!(made.success());
        let odd = Tree::read(&d).unwrap();
        let e = odd.digest().unwrap_err();
        assert!(e.starts_with("pipe is neither"), "{e}");
        remove(&d).unwrap();
    }

    /// A directory replaced by a link out of the tree: nothing is read from
    /// where it leads, and nothing is written or removed there.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_link_in_place_of_a_directory_is_not_followed() {
        let d = tmp("link");
        let (tree, out) = (d.join("tree"), d.join("out"));
        for dir in [&tree, &out] {
            fs::create_dir(dir).unwrap();
        }
        fs::write(out.join("f"), "x").unwrap();
        std::os::unix::fs::symlink(&out, tree.join("a")).unwrap();
        let (f, new) = (tree.join("a/f"), tree.join("a/new"));
        let node = Tree::read(&out).unwrap().0.remove(&b"f"[..]).unwrap();
        let moved = |r: Result<(), Fault>| assert!(matches!(r, Err(Fault::Moved(_))), "{r:?}");
        moved(contents(&f).map(drop));
        moved(put(&f, b"y", 0o644));
        moved(put(&new, b"y", 0o644));
        moved(make_dir(&new));
        moved(take_away(&f, &node));
        moved(copy_file(&f, &tree.join("g"), &node));
        assert_eq!(fs::read(out.join("f")).unwrap(), b"x");
        assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
        // The last name itself: a link there is replaced, not followed.
        std::os::unix::fs::symlink(out.join("f"), tree.join("l")).unwrap();
        put(&tree.join("l"), b"z", 0o600).unwrap();
        assert_eq!(fs::read(tree.join("l")).unwrap(), b"z");
        assert_eq!(fs::read(out.join("f")).unwrap(), b"x");
        remove(&d).unwrap();
    }

    /// A file that has the name a new one is written under is not removed.
    #[test]
    fn a_file_beside_the_new_one_is_left_alone() {
        let d = tmp("beside");
        fs::write(d.join("f.om-loop-new"), "x").unwrap();
        assert!(put(&d.join("f"), b"y", 0o644).is_err());
        assert_eq!(fs::read(d.join("f.om-loop-new")).unwrap(), b"x");
        remove(&d).unwrap();
    }

    /// A name as long as the file system takes is written too.
    #[test]
    fn a_file_with_the_longest_name_is_put() {
        let d = tmp("long");
        for name in [
            "n".repeat(255),
            "n".repeat(244),
            format!("n{}", "é".repeat(127)),
        ] {
            put(&d.join(&name), b"y", 0o644).unwrap();
            assert_eq!(fs::read(d.join(&name)).unwrap(), b"y");
        }
        assert_eq!(fs::read_dir(&d).unwrap().count(), 3);
        remove(&d).unwrap();
    }

    /// A script that outlived its supervisor can put a pipe in a file's
    /// place between a look and the read.
    #[test]
    fn a_pipe_is_refused_and_not_waited_at() {
        let d = tmp("pipe");
        let pipe = d.join("p");
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        assert!(made.unwrap().success());
        let (tell, told) = std::sync::mpsc::channel();
        std::thread::spawn(move || tell.send(contents(&pipe)));
        let got = told
            .recv_timeout(Duration::from_secs(20))
            .expect("it waits");
        assert!(got.is_err(), "{got:?}");
        remove(&d).unwrap();
    }

    /// A folder a step left readable and not searchable is skipped, not a
    /// fault of the call. Root searches it all the same.
    #[test]
    fn a_folder_that_cannot_be_searched_is_left_out() {
        use std::os::unix::fs::PermissionsExt;
        let from = tmp("unsearched");
        fs::create_dir(from.join("d")).unwrap();
        fs::write(from.join("d/f"), "x").unwrap();
        let mode = |m| fs::set_permissions(from.join("d"), Permissions::from_mode(m)).unwrap();
        mode(0o444);
        let sizes = size(&from);
        let tree = Tree::read(&from).map(|t| t.odd().is_some());
        let searched = fs::metadata(from.join("d/f")).is_ok();
        mode(0o755);
        assert_eq!(sizes.unwrap(), u64::from(searched));
        assert_eq!(tree.unwrap(), !searched);
    }

    /// A recorded file is read through no link and from no pipe or device; a
    /// file someone names may be a link to one.
    #[test]
    fn a_recorded_file_is_regular_and_a_named_one_may_be_a_link() {
        let d = tmp("record");
        fs::write(d.join("f"), "x").unwrap();
        std::os::unix::fs::symlink("f", d.join("l")).unwrap();
        std::os::unix::fs::symlink("/dev/zero", d.join("z")).unwrap();
        let made = std::process::Command::new("mkfifo")
            .arg(d.join("p"))
            .status();
        assert!(made.unwrap().success());
        assert_eq!(read_what(&d.join("f"), "record").unwrap(), b"x");
        assert_eq!(read_named(&d.join("l"), "record").unwrap(), b"x");
        for (name, kind) in [("l", "a link"), ("p", "a pipe")] {
            let e = read_what(&d.join(name), "record").unwrap_err();
            assert!(e.contains("not a regular file") && e.contains(kind), "{e}");
        }
        for name in ["z", "p"] {
            let e = read_named(&d.join(name), "record").unwrap_err();
            assert!(e.contains("not a regular file"), "{e}");
        }
        let _ = remove(&d);
    }
}
