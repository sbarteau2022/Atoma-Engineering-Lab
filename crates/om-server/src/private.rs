//! A directory only its owner's account can enter (packet HARDEN-1).
//!
//! Provenance: written in this repository (2026-12-24, packet HARDEN-1,
//! ONE_MIND.md §8.4.48). No source file is carried.
//!
//! A run record, a relay record and a tap's output hold what clients sent
//! and what the model answered. The server made their directories with the
//! process's umask, which on most machines lets every local account list
//! and read them (threat model `evidence/review/sec-r22.txt`, gap 7).
//!
//! The first form of this module set such a directory to mode 0700 and
//! looked at nothing else. The independent review of the packet (2026-12-24,
//! findings SE-2 and SE-3) showed what that let through: a directory of
//! another account whose mode was already 0700 passed, and its owner read
//! the record; a link at the name was followed; and a directory the server
//! made stood open between being made and being closed. The rule now lives
//! in one place for the server and the harness, [`om_jail::private`]: the
//! directory is this process's user's own, it is a directory and not a
//! link, it is not a shared (sticky) one, and one that is made is made
//! closed. [`keep_empty`] is that rule for a record, which is written once
//! into a new or empty directory.
//!
//! The second review (2026-12-24) added three things. The rule now also
//! holds the directories above the name (findings SP-1 and SP-2, in
//! [`om_jail::private`]): each is this account's or root's and none is
//! writable by every account unless its sticky bit is set, so no other
//! account can put a directory of its own at the name. The server says on
//! standard error when it closed a directory that stood open (SP-11a): a
//! folder shared with a group on purpose is closed all the same, and its
//! operator is told. And the folder of `--restore-points` is held to the
//! rule ([`keep`], SP-7), which the engine made at the umask.
//!
//! The third review (2026-12-24, finding R3-3) added the entries of that
//! folder. It is taken with what it holds, and what it holds was taken on
//! trust: a link or another account's file there was read back or written
//! through. [`entries_are_own`] holds each entry to the rule for a name
//! inside a kept directory. It answers one of two kinds ([`NotOwn`], fourth
//! review, finding S4-1): the folder could not be listed, or an entry is
//! not this account's own. The two ask different things of the operator,
//! and the first was said in the words of the second.
//!
//! What it does not do. It does not encrypt: the owner's account, root and
//! a backup read the record as before. It does not set the modes of the
//! files inside, which keep the umask; a copy made with `cp -r` or `tar`
//! to a place others can enter is readable there. A directory above that a
//! group may write is not refused, so a record belongs under directories
//! no other account can write. On a system that is not Unix there are no
//! owners or modes and the directory is only made.

use om_jail::private::Kept;
use std::path::Path;

/// The mode a record's directory has: its owner may list, enter and write,
/// and nobody else may do anything.
pub const OWNER_ONLY: u32 = om_jail::private::OWNER_ONLY;

/// What the server says when the rule answered `kept` for `dir` (second
/// review, finding SP-11a): one line when the directory stood open to other
/// accounts and was closed, because what it held could be read until then
/// and a folder shared on purpose is not shared any more. Nothing for a
/// directory that was made or that stood closed.
fn closed_line(dir: &Path, kept: Kept) -> Option<String> {
    (kept == Kept::Closed).then(|| {
        format!(
            "om-server: {}: the directory stood open to other accounts; closed now (mode 0700)",
            dir.display()
        )
    })
}

/// Says [`closed_line`] on standard error, if there is one.
fn say_if_closed(dir: &Path, kept: Kept) {
    if let Some(line) = closed_line(dir, kept) {
        eprintln!("{line}");
    }
}

/// Makes `dir` this account's own closed directory for a record, or says
/// why it cannot be ([`om_jail::private::keep_empty`]): it is held to being
/// empty before its mode is touched and again once it is closed, when no
/// other account can put anything in it. A directory that stood open to
/// other accounts is closed, and one line on standard error says so
/// (second review, finding SP-11a); one that was made, or stood closed,
/// is taken without a word.
pub fn keep_empty(dir: &Path) -> Result<(), String> {
    match om_jail::private::keep_empty(dir) {
        Ok(kept) => {
            say_if_closed(dir, kept);
            Ok(())
        }
        Err(om_jail::private::NotKept::Holds) => Err(format!(
            "{}: not empty; a record is written to a new or empty directory",
            dir.display()
        )),
        Err(om_jail::private::NotKept::Refused(why)) => Err(why),
    }
}

/// Makes `dir` this account's own closed directory, or says why it cannot
/// be ([`om_jail::private::keep`]), for a folder that may hold what an
/// earlier run left there: the restore points of `--restore-points`
/// (second review, finding SP-7). Unlike [`keep_empty`] it takes a
/// directory that holds files. The files keep their modes: the directory
/// is what keeps them from other accounts. A directory that stood open is
/// closed and one line on standard error says so, as for a record. What the
/// directory holds is not looked at here: that is [`entries_are_own`].
pub fn keep(dir: &Path) -> Result<(), String> {
    let kept = om_jail::private::keep(dir)?;
    say_if_closed(dir, kept);
    Ok(())
}

/// Why [`entries_are_own`] did not take a folder (fourth review, finding
/// S4-1). The caller says each in its own words: a folder that could not be
/// listed holds no entry anyone found, so there is none to remove.
#[derive(Debug, PartialEq, Eq)]
pub enum NotOwn {
    /// The folder could not be listed, so no entry was looked at. The text
    /// is the system's error.
    CannotList(String),
    /// The folder can be listed and not entered (mode 0400 or 0600 of this
    /// account's own), so no entry in it can be looked at.
    CannotEnter(String),
    /// An entry is not this account's own file or directory. The text
    /// names the entry and says why.
    Entry(String),
}

/// Holds every entry of the kept folder `dir` to the rule for a name inside
/// one ([`om_jail::private::own`]): a regular file or a directory of this
/// account's own, no link, no file with a second name, no pipe, socket or
/// device (third review, finding R3-3). [`keep`] takes a folder with what
/// it holds, and another account may have put an entry there while the
/// folder was writable for it. The store of restore points reads such an
/// entry back into later runs, or writes through it as this account. Call
/// this after [`keep`], whatever `keep` answered: once the folder is closed
/// no other account adds an entry. The first entry that fails, in the order
/// of the names, is the refusal ([`NotOwn::Entry`]), and the text names the
/// entry and says why. A folder that cannot be listed is the other refusal
/// ([`NotOwn::CannotList`]): [`keep`] takes a folder of this account's own
/// whose mode keeps even its owner from reading it (0300), because it is
/// closed to everyone else. A folder its owner can list and not enter
/// (0400, 0600) is the third ([`NotOwn::CannotEnter`]): the look at an
/// entry is then refused for the folder's mode, whatever the entry is
/// (review of the fourth round's fixes: it was refused as an entry that is
/// not this account's own).
///
/// What it does not do. It looks at the folder's own entries, one level
/// deep: it does not look inside a directory entry. A file of this
/// account's own that another account wrote before the folder was closed is
/// not told apart from the server's own. On a system that is not Unix there
/// are no owners and nothing is checked.
pub fn entries_are_own(dir: &Path) -> Result<(), NotOwn> {
    let cannot = |e: std::io::Error| NotOwn::CannotList(e.to_string());
    let mut names = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(cannot)? {
        names.push(entry.map_err(cannot)?.path());
    }
    names.sort();
    names.iter().try_for_each(|name| {
        // The right to enter the folder is what a look at a name in it
        // needs: an entry's own mode never refuses the look.
        match std::fs::symlink_metadata(name) {
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                Err(NotOwn::CannotEnter(e.to_string()))
            }
            _ => om_jail::private::own(name).map_err(NotOwn::Entry),
        }
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn mode(dir: &Path) -> u32 {
        std::fs::symlink_metadata(dir).unwrap().permissions().mode() & 0o7777
    }

    /// The rule's own tests are `om-jail/tests/private.rs`. Here: what a
    /// record adds, and that the server's three callers reach the rule.
    #[test]
    fn private_a_record_directory_is_made_closed_or_closed_and_must_be_empty() {
        let top = std::env::temp_dir().join(format!("om-private-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&top);
        // Not there: made, closed from the start, with the directory above.
        let dir = top.join("record");
        keep_empty(&dir).unwrap();
        assert_eq!(mode(&dir), OWNER_ONLY);
        // There, empty and open to others: closed.
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        keep_empty(&dir).unwrap();
        assert_eq!(mode(&dir), OWNER_ONLY);
        // Holding something: refused, and its mode is not touched.
        std::fs::write(dir.join("left"), b"x").unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        let held = keep_empty(&dir).unwrap_err();
        assert!(held.contains("not empty"), "{held}");
        assert_eq!(mode(&dir), 0o755);
        // A link at the name is refused and its target left as it was.
        let (target, link) = (top.join("target"), top.join("link"));
        std::fs::create_dir(&target).unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let linked = keep_empty(&link).unwrap_err();
        assert!(linked.contains("the name is a link"), "{linked}");
        assert_eq!(mode(&target), 0o755);
        std::fs::remove_dir_all(&top).unwrap();
    }

    /// Second review, finding SP-11a: the line the server says when it
    /// closed a directory that stood open, and only then. That the server
    /// says it is shown through the binary in `tests/relay.rs`.
    #[test]
    fn private_only_a_directory_that_stood_open_is_spoken_of() {
        let dir = Path::new("/srv/record");
        assert_eq!(
            closed_line(dir, Kept::Closed).as_deref(),
            Some(
                "om-server: /srv/record: the directory stood open to other accounts; closed \
                 now (mode 0700)"
            )
        );
        assert_eq!(closed_line(dir, Kept::Made), None);
        assert_eq!(closed_line(dir, Kept::Stood), None);
    }
}
