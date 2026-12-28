//! Files of this account's own: a name inside a kept directory, a record
//! that is appended to, a file that is read or made once.
//!
//! Provenance: written in this repository (2026-12-24, packet HARDEN-1). No
//! source file is carried.

use crate::rights::{close, euid, open_to_others, this_account_s};
use crate::{plain, Kept, OWNER_FILE};
use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;

const WHY_FILE: &str = "this file is this account's own record (mode 0600)";
const NOT_A_RECORD: (&str, &str) = (
    "not a regular file (a link, a directory or a device)",
    "a record is a file of its own",
);

/// Holds a name that is about to be used inside a kept directory to the
/// directory's rules: what stands at `path` is a directory or a regular file,
/// not a link, this user's, and a file has one name. A name nothing stands at
/// passes. An entry planted while the directory stood open is refused here
/// instead of being written through.
pub fn own(path: &Path) -> Result<(), String> {
    let path = plain(path);
    let say = |what: &str, why: &dyn std::fmt::Display| {
        format!(
            "{}: {what} ({why}); remove it or name another directory",
            path.display()
        )
    };
    let found = match std::fs::symlink_metadata(&path) {
        Ok(found) => found,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(say("cannot look at the name", &e)),
    };
    if found.file_type().is_symlink() {
        return Err(say(
            "the name is a link",
            &"what is written here is not written through a link",
        ));
    }
    this_account_s(&found).map_err(|(what, why)| say(what, &why))?;
    if !found.is_dir() && !found.is_file() {
        return Err(say(
            "it is neither a directory nor a regular file",
            &"a pipe, a socket or a device keeps nothing",
        ));
    }
    Ok(())
}

/// Opens `path` for appending as a file of this account's own, made with
/// mode 0600 if nothing is there. Refused: a link, what is not a regular
/// file, a second name, another account's file. A file others have a right on
/// is closed to them and the answer says so ([`Kept::Closed`]): whoever
/// opened it while it stood open still reads all that is appended. A file
/// made here never stands open ([`Kept::Made`]), unless a directory passes a
/// macOS access list on to it, which is taken away and answered
/// [`Kept::Closed`].
pub fn append_own(path: &Path) -> Result<(File, Kept), String> {
    let path = plain(path);
    let say = |what: &str, why: &dyn std::fmt::Display| {
        format!("{}: {what} ({why}); {WHY_FILE}", path.display())
    };
    let not_a_record = || say(NOT_A_RECORD.0, &NOT_A_RECORD.1);
    // A link would put the record where its name does not say, and a device
    // takes every byte and keeps none. Looked at before the open so that no
    // device is opened; held again on the descriptor below.
    let absent = match std::fs::symlink_metadata(&path) {
        Ok(named) if !named.is_file() => return Err(not_a_record()),
        Ok(_) => false,
        Err(e) if e.kind() == ErrorKind::NotFound => true,
        Err(e) => return Err(say("cannot look at the name", &e)),
    };
    let file = OpenOptions::new()
        .append(true)
        .create(true)
        .mode(OWNER_FILE)
        // No link is followed at the name, and a pipe put there since the
        // look above fails the open instead of holding it.
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(&path)
        .map_err(|e| {
            if e.raw_os_error() == Some(libc::ELOOP) {
                not_a_record()
            } else {
                say("cannot open the file", &e)
            }
        })?;
    let cannot = |e| say("cannot read the file's owner and mode", &e);
    let found = file.metadata().map_err(cannot)?;
    if !found.is_file() {
        return Err(not_a_record());
    }
    this_account_s(&found).map_err(|(what, why)| say(what, &why))?;
    // What the descriptor shows decides the answer, not what the name showed:
    // a file that has a right for others stood open, whoever made it and
    // whenever.
    if open_to_others(&file, &found).map_err(cannot)? {
        close(&file, OWNER_FILE).map_err(|(what, why)| say(what, &why))?;
        return Ok((file, Kept::Closed));
    }
    Ok((file, if absent { Kept::Made } else { Kept::Stood }))
}

/// Reads `path`, at most `max` bytes, as a file nobody else could have
/// written or can read: regular, no link, this account's own, one name, no
/// right for group or others. It closes nothing: only the person who left a
/// file open can say what happened to it. The bytes are read into one buffer
/// that never moves, so a caller that overwrites it leaves no copy.
pub fn read_own(path: &Path, max: usize) -> Result<Vec<u8>, String> {
    let path = plain(path);
    let say =
        |what: &str, why: &dyn std::fmt::Display| format!("{}: {what} ({why})", path.display());
    let mut file = open_own(&path)?;
    let mut bytes = vec![0; max.saturating_add(1)];
    let mut len = 0;
    while len < bytes.len() {
        match std::io::Read::read(&mut file, &mut bytes[len..]) {
            Ok(0) => break,
            Ok(n) => len += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => {
                bytes.fill(0);
                return Err(say("cannot read the file", &e));
            }
        }
    }
    if len > max {
        bytes.fill(0);
        return Err(say(
            "the file is too long to be what is asked for",
            &format_args!("more than {max} bytes"),
        ));
    }
    bytes.truncate(len);
    Ok(bytes)
}

/// Opens a file for [`read_own`]. The descriptor decides: no link is followed
/// at the name, and a pipe there does not hold the open.
fn open_own(path: &Path) -> Result<File, String> {
    let say =
        |what: &str, why: &dyn std::fmt::Display| format!("{}: {what} ({why})", path.display());
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(|e| {
            if e.raw_os_error() == Some(libc::ELOOP) {
                say(
                    "the name is a link, and a link is not followed",
                    &"name the file",
                )
            } else {
                say("cannot open the file", &e)
            }
        })?;
    let cannot = |e| say("cannot read the file's owner and mode", &e);
    let found = file.metadata().map_err(cannot)?;
    if !found.is_file() {
        return Err(say(
            "not a regular file",
            &"a directory, a pipe or a device",
        ));
    }
    this_account_s(&found).map_err(|(what, why)| say(what, &why))?;
    if open_to_others(&file, &found).map_err(cannot)? {
        return Err(say(
            "other accounts have a right on the file; see who could read or change it, \
             then close it (chmod 600; on macOS also chmod -N)",
            &format_args!("mode {:o}, uid {}", found.mode() & 0o7777, euid()),
        ));
    }
    Ok(file)
}

/// Makes the file `path`, closed to every other account from the start
/// (mode 0600), to write what is not meant for them. Refused if anything
/// stands at the name, a link too, and on macOS if the directory passes an
/// access list on to the file: whoever it names could have opened it already.
pub fn new_own(path: &Path) -> std::io::Result<File> {
    let path = plain(path);
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(OWNER_FILE)
        .open(&path)?;
    let listed = crate::rights::acl::allows(&file);
    if !matches!(listed, Ok(false)) {
        // Nothing is in it yet; the refusal is the error to report.
        let _ = std::fs::remove_file(&path);
        listed?;
        return Err(std::io::Error::new(
            ErrorKind::PermissionDenied,
            format!(
                "{}: the directory passes an access list on to what is made in it, which \
                 gives other accounts a right; remove the list (chmod -N)",
                path.display()
            ),
        ));
    }
    Ok(file)
}

/// Writes `bytes` to the new file `path` ([`new_own`]) whole and durably, or
/// leaves nothing there: the file is synced, then the directory it stands in,
/// which holds its name; without that a power cut can lose a file reported as
/// written. If the write or either sync fails, the file this call
/// made is removed, so the next try finds the name free. A name already taken
/// is refused ([`std::io::ErrorKind::AlreadyExists`]) and left as it is. A
/// process killed part of the way leaves a part file.
pub fn write_new_own(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let path = plain(path);
    let mut file = new_own(&path)?;
    let written = std::io::Write::write_all(&mut file, bytes)
        .and_then(|()| file.sync_all())
        .and_then(|()| sync_parent(&path));
    if written.is_err() {
        drop(file);
        // The error of the write is the one to report; a removal that fails
        // too leaves a part file, which the next try refuses by name.
        let _ = std::fs::remove_file(&path);
    }
    written
}

/// Syncs the directory `path` stands in: that is where a new name is kept.
pub fn sync_parent(path: &Path) -> std::io::Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    File::open(parent)?.sync_all()
}
