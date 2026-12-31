//! Folders of this account's own: kept, kept again, and held by a
//! descriptor.
//!
//! Provenance: written in this repository (2026-12-24, packet HARDEN-1). No
//! source file is carried.

use crate::rights::{self, close, euid, open_to_others, others, STICKY};
use crate::{plain, Kept, OWNER_ONLY};
use std::fs::{File, Metadata, OpenOptions, Permissions};
use std::io::ErrorKind;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

const WHY_DIR: &str = "what is written here holds what clients sent and what the model \
                       answered, and is kept from other accounts (mode 0700, this \
                       account's own directory)";
const SHARED: (&str, &str) = (
    "the directory is a shared one (its sticky bit is set) and is not taken from the \
     accounts that share it",
    "name a directory of its own inside it",
);
/// Makes a refusal from what was found and why.
type Say<'a> = &'a dyn Fn(&str, &dyn std::fmt::Display) -> String;

/// Makes `dir` a directory only this process's account can reach, or says why
/// it cannot be. Refusals that need no change come first. Every directory
/// above it is this account's or root's, not writable by every account (a
/// sticky one may be: `/tmp`) and, on Linux, not by another account its
/// access list names; a link on the way is followed and is this account's or
/// root's too. Missing, `dir` is made with [`OWNER_ONLY`], and what is
/// missing above it for its owner alone to write (0755 less the umask).
/// Standing, it is a directory and not a link, this process's user's, not
/// sticky and not the root directory; any right of group or others is then
/// taken away. One its owner cannot open is left as it is, and refused if
/// others have a right on it (giving an owner's rights back is
/// [`keep_again`]'s). A directory this call made and has to refuse is removed
/// again.
pub fn keep(dir: &Path) -> Result<Kept, String> {
    keep_at(&plain(dir), false, false)
}

/// What [`keep`] would answer for `dir` as it stands, with nothing made or
/// changed, for a caller that has to refuse before it changes the first of
/// several directories. `keep` answers again when it acts, and can then still
/// fail where only the system can say (a directory above that this account
/// cannot write, an immutable one).
pub fn would_keep(dir: &Path) -> Result<Kept, String> {
    keep_at(&plain(dir), false, true)
}

/// [`keep`] for a directory this process kept and has used since. A command
/// it ran as the same user can open the directory, set its sticky bit or take
/// its owner's own rights away, so it is closed again whatever its mode says
/// ([`Kept::Made`] when it was gone). The refusals of `keep` stand; the one
/// for a directory above comes after this one is closed, or first where
/// nothing stands at the name. Two refusals leave it as it is, and the caller
/// has to say so: its owner cannot enter a directory above it
/// ([`Held::keep_again`] closes that one), or cannot open it where no
/// descriptor can be had without a right to read (not Linux, or no `/proc`)
/// while another account can change a directory above.
pub fn keep_again(dir: &Path) -> Result<Kept, String> {
    keep_at(&plain(dir), true, false)
}

/// A directory this process keeps, held by a descriptor from when it was
/// taken ([`hold`]). The descriptor stays on the directory whatever a
/// command does to its name, its mode or the directories above it, and no
/// program this process starts inherits it.
#[derive(Debug)]
pub struct Held {
    dir: PathBuf,
    handle: File,
}

/// What [`Held::keep_again`] answers for a directory whose name is safe to
/// use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Again {
    /// It stood closed.
    Stood,
    /// It stood open to others and is closed now.
    Closed,
    /// Nothing stood at the name: a new directory was made there, and is
    /// the one held from now on. The one held before was moved away or
    /// removed, and is closed wherever it stands.
    Made {
        /// The directory held before stood open to others when it was asked.
        was_open: bool,
    },
}

/// What [`Held::keep_again`] has to refuse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lost {
    /// The directory itself is closed, and its name does not lead to it
    /// safely any more: the name cannot be looked at, holds something else,
    /// or stands under a directory another account can change.
    Name {
        /// The directory stood open to others when it was asked.
        was_open: bool,
        /// What is wrong with the name.
        why: String,
    },
    /// The directory could not be closed.
    Open(String),
}

/// [`keep`], and a hold on the directory it answered for. What is held is
/// checked on the descriptor itself, so a directory put at the name in
/// between is held to the same rules.
pub fn hold(dir: &Path) -> Result<(Held, Kept), String> {
    let dir = plain(dir);
    let kept = keep_at(&dir, false, false)?;
    let (handle, found) = open_held(&dir)?;
    let kept = match (kept, found) {
        (Kept::Stood, Kept::Closed) => Kept::Closed,
        (kept, _) => kept,
    };
    Ok((Held { dir, handle }, kept))
}

impl Held {
    /// The name the directory was taken by.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// [`keep_again`] for a held directory. It is closed first, through the
    /// descriptor, whatever became of its name (a command can take away the
    /// right to look at it); then the name is asked, and one that holds
    /// another directory is refused ([`Lost::Name`]).
    pub fn keep_again(&mut self) -> Result<Again, Lost> {
        let say = about(&self.dir);
        let by_hand = on_descriptor(&self.handle, false, true, false, false, &say);
        let by_hand = by_hand.map_err(Lost::Open)?;
        let was_open = by_hand == Kept::Closed;
        let lost = |why| Lost::Name { was_open, why };
        let by_name = keep_at(&self.dir, true, false).map_err(lost)?;
        if by_name == Kept::Made {
            self.handle = open_held(&self.dir).map_err(lost)?.0;
            return Ok(Again::Made { was_open });
        }
        same(&self.dir, &self.handle).map_err(lost)?;
        Ok(if was_open || by_name == Kept::Closed {
            Again::Closed
        } else {
            Again::Stood
        })
    }

    /// A path to the held directory that does not go by its name, for this
    /// process alone: a program it starts has other descriptors. What is
    /// written through it lands in the directory held, whatever stands at
    /// the name ([`Lost::Name`]). It lasts as long as this hold, or until
    /// [`Held::keep_again`] answers [`Again::Made`]. On macOS the path is
    /// `/.vol/DEVICE/INODE`, which names the directory itself; it is not
    /// this process's alone, and it gives no right a name would not: macOS
    /// still asks for the right to enter the folders above, so an owner that
    /// took it from itself has no way there. `None` where no such path leads
    /// to the directory (that case, no `/proc` on Linux, a volume that
    /// answers no `/.vol` name, or another system).
    pub fn way(&self) -> Option<PathBuf> {
        way(&self.handle)
    }
}

/// What stops [`keep_empty`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NotKept {
    /// The directory holds something. Found at the first look, its mode was
    /// not touched; found at the second, the directory is closed by then.
    Holds,
    /// Why [`keep`] refused it, or why it could not be listed.
    Refused(String),
}

/// Whether `dir` holds anything; `None` when it is not there.
fn holds_something(dir: &Path) -> Result<Option<bool>, NotKept> {
    match std::fs::read_dir(dir) {
        Ok(mut entries) => Ok(Some(entries.next().is_some())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(NotKept::Refused(format!(
            "{}: cannot list the directory: {e}",
            dir.display()
        ))),
    }
}

/// [`keep`] for what is written once into a new or empty directory: a
/// record, a dispatch, a trial. A directory that already holds something is
/// refused before its mode is touched, so a refusal changes nothing; and it
/// is looked at again once it is closed, because from then on no other
/// account can put anything in it. A directory that is gone by then is
/// refused: before it is kept a missing directory holds nothing, after it a
/// missing directory is one that somebody took away.
pub fn keep_empty(dir: &Path) -> Result<Kept, NotKept> {
    if holds_something(dir)? == Some(true) {
        return Err(NotKept::Holds);
    }
    let kept = keep(dir).map_err(NotKept::Refused)?;
    empty_after(dir, kept, holds_something(dir)?)
}

/// What [`keep_empty`] answers once `dir` is kept and was looked at again:
/// `held` is what [`holds_something`] said then.
fn empty_after(dir: &Path, kept: Kept, held: Option<bool>) -> Result<Kept, NotKept> {
    match held {
        Some(false) => Ok(kept),
        Some(true) => Err(NotKept::Holds),
        None => Err(NotKept::Refused(format!(
            "{}: the directory is gone again since it was closed; something else is \
             changing this name",
            dir.display()
        ))),
    }
}

/// Whether `uid` has an account in the user namespace whose map is `map`
/// (`/proc/self/uid_map`: first id inside, first id outside, count). A line
/// that cannot be read counts as holding it, the strict answer.
#[cfg(any(target_os = "linux", test))]
fn mapped(map: &str, uid: u32) -> bool {
    map.lines().any(|line| {
        let mut fields = line.split_whitespace().map(str::parse::<u64>);
        match (fields.next(), fields.next(), fields.next()) {
            (Some(Ok(inside)), Some(Ok(_)), Some(Ok(count))) => {
                (inside..inside.saturating_add(count)).contains(&u64::from(uid))
            }
            _ => true,
        }
    })
}

/// Whether an owner shown as `uid` is one that has no account in this
/// process's user namespace: the kernel shows every such owner as its
/// overflow user, and that id is itself outside the namespace's map.
/// Where there are no user namespaces, or their files cannot be read,
/// no owner is taken as such.
#[cfg(target_os = "linux")]
fn outside_this_namespace(uid: u32) -> bool {
    let overflow = std::fs::read_to_string("/proc/sys/kernel/overflowuid")
        .ok()
        .and_then(|text| text.trim().parse::<u32>().ok())
        .unwrap_or(65534);
    uid == overflow
        && std::fs::read_to_string("/proc/self/uid_map").is_ok_and(|map| !mapped(&map, uid))
}

#[cfg(not(target_os = "linux"))]
fn outside_this_namespace(_uid: u32) -> bool {
    false
}

/// Whether `uid` is an account other than this process's that is
/// neither root nor the machine's: an owner outside this process's user
/// namespace is the machine's, as root is.
fn another_account(uid: u32) -> bool {
    uid != euid() && uid != 0 && !outside_this_namespace(uid)
}

/// One directory on the way to a kept name: this account's or root's, not
/// writable by every account unless its sticky bit keeps each name in it for
/// the name's owner, and not writable by another account its access list
/// names.
fn above_is_kept(above: &Path, found: &Metadata) -> Result<(), String> {
    let (uid, mode) = (found.uid(), found.mode());
    if another_account(uid) {
        return Err(format!(
            "{} belongs to another account (owner uid {uid}, this process uid {})",
            above.display(),
            euid()
        ));
    }
    if mode & 0o002 != 0 && mode & STICKY == 0 {
        return Err(format!(
            "{} can be written by every account (mode {:o}, no sticky bit)",
            above.display(),
            mode & 0o7777
        ));
    }
    // The group bits of a directory with an access list are its mask, so no
    // named account writes where they show no write.
    if mode & 0o020 != 0 && mode & STICKY == 0 {
        if let Some(uid) = named_writer(above)
            .map_err(|e| format!("cannot read the access list of {}: {e}", above.display()))?
        {
            return Err(format!(
                "{} can be written by another account through its access list (uid {uid})",
                above.display()
            ));
        }
    }
    Ok(())
}

/// The first other account the access list of `dir` names with a right to
/// write (the caller has seen that the mask allows it). The attribute is a
/// version, then entries of tag, rights and id, all little-endian.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn named_writer(dir: &Path) -> std::io::Result<Option<u32>> {
    const NAMED_USER: u16 = 0x02;
    const WRITE: u16 = 0x02;
    let path = std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(dir.as_os_str()))?;
    // The most an extended attribute holds.
    let mut list = vec![0u8; 1 << 16];
    // SAFETY: both strings end in a zero byte and the length is the buffer's.
    let got = unsafe {
        libc::lgetxattr(
            path.as_ptr(),
            c"system.posix_acl_access".as_ptr(),
            list.as_mut_ptr().cast(),
            list.len(),
        )
    };
    let Ok(got) = usize::try_from(got) else {
        let e = std::io::Error::last_os_error();
        return match e.raw_os_error() {
            Some(libc::ENODATA | libc::ENOTSUP) => Ok(None),
            _ => Err(e),
        };
    };
    Ok(list[..got].get(4..).and_then(|entries| {
        entries.as_chunks::<8>().0.iter().find_map(|e| {
            let half = |at| u16::from_le_bytes([e[at], e[at + 1]]);
            let uid = u32::from_le_bytes([e[4], e[5], e[6], e[7]]);
            (half(0) == NAMED_USER && half(2) & WRITE != 0 && another_account(uid)).then_some(uid)
        })
    }))
}

#[cfg(not(target_os = "linux"))]
fn named_writer(_dir: &Path) -> std::io::Result<Option<u32>> {
    Ok(None)
}

/// Walks the way to `dir` from the root as the system does, links followed,
/// and holds every directory passed to [`above_is_kept`]; the last name is
/// [`keep`]'s own. A link is held to the owner rule itself: in a sticky
/// directory another account's link passes the rule on directories, and that
/// account can point it elsewhere. What does not stand is passed over unless
/// `standing`: this process is about to make it. Once the name is kept the
/// walk is made again with `standing`, so that what another account put on
/// the way meanwhile (a shared directory takes new names from all) is held to
/// the rule too.
fn above_are_kept(dir: &Path, standing: bool) -> Result<(), String> {
    use std::ffi::OsString;
    use std::path::{Component, PathBuf};
    fn push(names: &mut Vec<OsString>, way: &Path) {
        for part in way.components().rev() {
            match part {
                Component::Normal(name) => names.push(name.to_os_string()),
                Component::ParentDir => names.push(OsString::from("..")),
                Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
            }
        }
    }
    let whole = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("cannot read the working directory: {e}"))?
            .join(dir)
    };
    let Some(above) = whole.parent() else {
        return Ok(()); // the root itself: nothing is above it
    };
    // The names still to pass, the next one last.
    let mut names = Vec::new();
    push(&mut names, above);
    let mut at = PathBuf::from("/");
    let root = std::fs::metadata(&at).map_err(|e| format!("cannot look at /: {e}"))?;
    above_is_kept(&at, &root)?;
    let mut links = 0;
    while let Some(name) = names.pop() {
        if name == ".." {
            at.pop();
            continue;
        }
        let next = at.join(&name);
        let found = match std::fs::symlink_metadata(&next) {
            Ok(found) => found,
            Err(e) if e.kind() == ErrorKind::NotFound && !standing => return Ok(()),
            Err(e) => return Err(format!("cannot look at {}: {e}", next.display())),
        };
        if found.file_type().is_symlink() {
            if another_account(found.uid()) {
                return Err(format!(
                    "{} is a link that belongs to another account (owner uid {}, this \
                     process uid {}), which can point it somewhere else",
                    next.display(),
                    found.uid(),
                    euid()
                ));
            }
            links += 1;
            if links > 40 {
                return Err(format!("too many links on the way at {}", next.display()));
            }
            let target = std::fs::read_link(&next)
                .map_err(|e| format!("cannot read the link {}: {e}", next.display()))?;
            if target.is_absolute() {
                at = PathBuf::from("/");
            }
            push(&mut names, &target);
            continue;
        }
        if !found.is_dir() && !standing {
            // Not a directory: making the directory below it fails on
            // this name and says so.
            return Ok(());
        }
        if !found.is_dir() {
            return Err(format!("{} is not a directory any more", next.display()));
        }
        above_is_kept(&next, &found)?;
        at = next;
    }
    Ok(())
}

fn open_directory(dir: &Path) -> std::io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(dir)
}

fn about(dir: &Path) -> impl Fn(&str, &dyn std::fmt::Display) -> String + '_ {
    move |what, why| format!("{}: {what} ({why}); {WHY_DIR}", dir.display())
}

/// Opens a kept directory to hold it, and holds what was opened to the
/// rules of [`keep`].
fn open_held(dir: &Path) -> Result<(File, Kept), String> {
    let say = about(dir);
    let handle = open_directory(dir).map_err(|e| say("cannot open the directory", &e))?;
    let kept = on_descriptor(&handle, false, false, false, false, &say)?;
    Ok((handle, kept))
}

/// The path the system gives to what is held, whatever its name: `/proc`'s
/// for the descriptor, or on macOS, which has no `/proc`, the volume's own
/// for the inode. It is looked at before it is handed out; `None` when it
/// does not lead to what is held.
fn way(handle: &File) -> Option<PathBuf> {
    let held = handle.metadata().ok()?;
    let way = PathBuf::from(if cfg!(target_os = "macos") {
        format!("/.vol/{}/{}", held.dev(), held.ino())
    } else {
        format!("/proc/self/fd/{}", std::os::fd::AsRawFd::as_raw_fd(handle))
    });
    let there = std::fs::metadata(&way).ok()?;
    ((there.dev(), there.ino()) == (held.dev(), held.ino())).then_some(way)
}

/// Whether the name still holds the held directory.
fn same(dir: &Path, handle: &File) -> Result<(), String> {
    let say = about(dir);
    let held = handle
        .metadata()
        .map_err(|e| say("cannot read the held directory", &e))?;
    let named = std::fs::symlink_metadata(dir).map_err(|e| say("cannot look at the name", &e))?;
    if (held.dev(), held.ino()) == (named.dev(), named.ino()) {
        return Ok(());
    }
    Err(say(
        "the name holds another directory than the one this process was given; the one it \
         was given stands elsewhere or is gone",
        &"something moved it",
    ))
}

/// `look` answers what would be done and does none of it (never with
/// `again`).
fn keep_at(dir: &Path, again: bool, look: bool) -> Result<Kept, String> {
    let say = about(dir);
    if dir.as_os_str().is_empty() {
        return Err(say("no directory is named", &"an empty path"));
    }
    let said = |reason: &Result<(), String>| {
        reason.as_ref().map_or_else(
            |why| {
                Err(say(
                    "a directory above it can be changed by another account, which could put \
                     a directory of its own at this name",
                    &format_args!(
                        "{why}; name a directory under directories of this account's own"
                    ),
                ))
            },
            |&()| Ok(()),
        )
    };
    let reason = above_are_kept(dir, false);
    let above = said(&reason);
    // At the start a refusal changes nothing. At the end the directory is
    // this process's own and is closed first, whatever stands above.
    if !again {
        above.clone()?;
    }
    let made = match std::fs::symlink_metadata(dir) {
        Ok(_) => false,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            if look {
                return Ok(Kept::Made);
            }
            // Nothing to close first: refused before anything is made.
            above.clone()?;
            if let Some(above) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
                // No right to write for group or others, whatever the umask.
                std::fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o755)
                    .create(above)
                    .map_err(|e| say("cannot make the directory above it", &e))?;
            }
            match std::fs::DirBuilder::new().mode(OWNER_ONLY).create(dir) {
                Ok(()) => true,
                // Made meanwhile: checked as one that stood.
                Err(e) if e.kind() == ErrorKind::AlreadyExists => false,
                Err(e) => return Err(say("cannot make the directory", &e)),
            }
        }
        Err(e) => return Err(say("cannot look at the name", &e)),
    };
    // Looked at again once the name stands: see [`above_are_kept`].
    let kept = closed(dir, made, again, look, &reason, &say).and_then(|kept| {
        if !look {
            said(&above_are_kept(dir, true))?;
        }
        Ok(kept)
    });
    if made && kept.is_err() {
        // Empty, so taken away again; what was made above it stays.
        let _ = std::fs::remove_dir(dir);
    }
    kept
}

/// The part of [`keep`] that answers on the directory itself. One descriptor,
/// opened without following a link, answers every question and takes the
/// change of mode: what is checked is what is changed, whatever happens to
/// the name meanwhile. `above` is what the rule on the directories above
/// answered.
fn closed(
    dir: &Path,
    made: bool,
    again: bool,
    look: bool,
    above: &Result<(), String>,
    say: Say<'_>,
) -> Result<Kept, String> {
    let handle = match open_directory(dir) {
        Ok(handle) => handle,
        Err(e) => {
            let named =
                std::fs::symlink_metadata(dir).map_err(|e| say("cannot look at the name", &e))?;
            if named.file_type().is_symlink() {
                return Err(say(
                    "the name is a link, and a link is not followed",
                    &"name the directory itself",
                ));
            }
            if !named.is_dir() {
                return Err(say("the name is not a directory", &e));
            }
            if e.kind() != ErrorKind::PermissionDenied || named.uid() != euid() {
                return Err(say("cannot open the directory", &e));
            }
            if again {
                // A command took its owner's own rights away (`chmod 077
                // .`): they are given back, then it is closed like any other.
                let handle = given_back(dir, above, say)?;
                return on_descriptor(&handle, false, true, true, false, say);
            }
            if named.mode() & STICKY != 0 {
                return Err(say(SHARED.0, &SHARED.1));
            }
            // Its mode keeps it even from its owner: closed to everyone
            // else too, unless (macOS) its access list says otherwise.
            #[cfg(target_os = "macos")]
            let listed =
                rights::acl::allows_at(dir).map_err(|e| say("cannot read its access list", &e))?;
            #[cfg(not(target_os = "macos"))]
            let listed = false;
            if others(named.mode()) == 0 && !listed {
                return Ok(if made { Kept::Made } else { Kept::Stood });
            }
            return Err(say("cannot open the directory", &e));
        }
    };
    on_descriptor(&handle, made, again, false, look, say)
}

/// What a descriptor has to show before the mode is set through it: a
/// directory, this account's own, and not the root directory.
fn its_own(handle: &File, say: Say<'_>) -> Result<Metadata, String> {
    let found = handle
        .metadata()
        .map_err(|e| say("cannot read the directory's owner and mode", &e))?;
    own_directory(found, say)
}

/// [`its_own`] on what was read of a directory, by descriptor or by name.
fn own_directory(found: Metadata, say: Say<'_>) -> Result<Metadata, String> {
    if !found.is_dir() {
        return Err(say("the name is not a directory", &"not a directory"));
    }
    rights::this_account_s(&found).map_err(|(what, why)| say(what, &why))?;
    // Closed, the root directory shuts every other account out of the machine.
    if std::fs::metadata("/").is_ok_and(|top| (top.dev(), top.ino()) == (found.dev(), found.ino()))
    {
        return Err(say(
            "the directory is the root directory, which is not closed to the other accounts \
             of the machine",
            &"name a directory of its own",
        ));
    }
    Ok(found)
}

/// A descriptor to read a directory its owner cannot open, once its owner's
/// rights are given back. The first one needs no right to read and follows no
/// link (`O_PATH`), and the mode is set through it (`/proc/self/fd`), so no
/// name is followed. Without `/proc` the way is [`by_name`].
#[cfg(target_os = "linux")]
fn given_back(dir: &Path, above: &Result<(), String>, say: Say<'_>) -> Result<File, String> {
    through("/proc/self/fd", dir, above, say)
}

/// [`given_back`], with the directory that names this process's
/// descriptors given, so that a test can take `/proc` away.
#[cfg(target_os = "linux")]
pub(super) fn through(
    descriptors: &str,
    dir: &Path,
    above: &Result<(), String>,
    say: Say<'_>,
) -> Result<File, String> {
    let no_right = libc::O_PATH | libc::O_DIRECTORY | libc::O_NOFOLLOW;
    let mut open = OpenOptions::new();
    let held = open.read(true).custom_flags(no_right).open(dir);
    let held = held.map_err(|e| say("cannot open the directory", &e))?;
    its_own(&held, say)?;
    let through = format!("{descriptors}/{}", std::os::fd::AsRawFd::as_raw_fd(&held));
    match std::fs::set_permissions(&through, Permissions::from_mode(OWNER_ONLY)) {
        Ok(()) => open
            .custom_flags(libc::O_DIRECTORY)
            .open(&through)
            .map_err(|e| say("its mode is 0700 now, but it cannot be opened", &e)),
        Err(e) if e.kind() == ErrorKind::NotFound => by_name(dir, above, say),
        Err(e) => Err(say(
            "cannot set the directory's mode through /proc/self/fd; it is left as it is",
            &e,
        )),
    }
}

#[cfg(not(target_os = "linux"))]
fn given_back(dir: &Path, above: &Result<(), String>, say: Say<'_>) -> Result<File, String> {
    by_name(dir, above, say)
}

/// [`given_back`] where no descriptor can be had without a right to read: the
/// mode is set by name. A name can be a link, so only under directories no
/// other account can change, and after one more look.
pub(super) fn by_name(
    dir: &Path,
    above: &Result<(), String>,
    say: Say<'_>,
) -> Result<File, String> {
    if let Err(why) = above {
        return Err(say(
            "the directory's owner cannot open it, and its mode is not set by name under a \
             directory another account can change, which could put a link at this name; it \
             is left as it is",
            why,
        ));
    }
    let named = std::fs::symlink_metadata(dir);
    own_directory(named.map_err(|e| say("cannot look at the name", &e))?, say)?;
    std::fs::set_permissions(dir, Permissions::from_mode(OWNER_ONLY)).map_err(|e| {
        say(
            "cannot give the directory back to its owner; it is left as it is",
            &e,
        )
    })?;
    open_directory(dir).map_err(|e| say("cannot open the directory", &e))
}

/// `changed` says the owner's rights were given back on the way here; `look`
/// stops before anything would be set.
fn on_descriptor(
    handle: &File,
    made: bool,
    again: bool,
    changed: bool,
    look: bool,
    say: Say<'_>,
) -> Result<Kept, String> {
    let found = its_own(handle, say)?;
    let mode = found.mode();
    if !again && mode & STICKY != 0 {
        return Err(say(SHARED.0, &SHARED.1));
    }
    let open = open_to_others(handle, &found)
        .map_err(|e| say("cannot read the directory's access list", &e))?;
    // At the end: whatever a command of this process did to it, no right for
    // others, no sticky bit, and its owner's own rights whole.
    let as_it_should_be = !open && (!again || (mode & STICKY == 0 && mode & 0o700 == 0o700));
    if !as_it_should_be {
        if look {
            return Ok(Kept::Closed);
        }
        close(handle, OWNER_ONLY).map_err(|(what, why)| say(what, &why))?;
    }
    // A directory this call made is the made one, whatever had to be set.
    Ok(match (made, as_it_should_be && !changed) {
        (true, _) => Kept::Made,
        (false, false) => Kept::Closed,
        (false, true) => Kept::Stood,
    })
}

#[cfg(test)]
mod tests {
    use super::{above_are_kept, by_name, empty_after, holds_something, mapped, Kept, NotKept};
    use crate::user;

    /// A directory that is gone once it was kept is
    /// refused; before it is kept, a missing one holds nothing.
    #[test]
    fn a_directory_gone_after_it_was_kept_is_refused() {
        let gone = std::env::temp_dir().join(format!("om-private-gone-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&gone);
        assert_eq!(holds_something(&gone), Ok(None));
        match empty_after(&gone, Kept::Made, None) {
            Err(NotKept::Refused(why)) => assert!(why.contains("gone again"), "{why}"),
            other => panic!("a directory that is gone was taken: {other:?}"),
        }
        assert_eq!(empty_after(&gone, Kept::Made, Some(false)), Ok(Kept::Made));
        assert_eq!(
            empty_after(&gone, Kept::Closed, Some(false)),
            Ok(Kept::Closed)
        );
        assert_eq!(
            empty_after(&gone, Kept::Stood, Some(true)),
            Err(NotKept::Holds)
        );
        std::fs::create_dir(&gone).unwrap();
        assert_eq!(holds_something(&gone), Ok(Some(false)));
        std::fs::write(gone.join("x"), b"").unwrap();
        assert_eq!(holds_something(&gone), Ok(Some(true)));
        // A file is no directory that is missing.
        assert!(holds_something(&gone.join("x")).is_err());
        std::fs::remove_dir_all(&gone).unwrap();
    }

    /// What does not stand yet is passed over before the name is made, and
    /// refused after; a way through as many links as the system follows (40)
    /// is walked, a longer one is not.
    #[test]
    fn the_way_is_whole_once_the_name_stands_and_not_longer_than_the_system_walks() {
        use std::os::unix::fs::symlink;
        let top = std::env::temp_dir().join(format!("om-private-way-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&top);
        std::fs::create_dir(&top).unwrap();
        std::fs::write(top.join("file"), b"").unwrap();
        for name in ["missing", "file"] {
            let dir = top.join(name).join("record");
            assert_eq!(above_are_kept(&dir, false), Ok(()), "{name}");
            assert!(above_are_kept(&dir, true).is_err(), "{name}");
        }
        std::fs::create_dir(top.join("0")).unwrap();
        // The system's own temporary directory can stand behind a link.
        let whole = top.canonicalize().unwrap();
        for k in 1..=41 {
            symlink((k - 1).to_string(), whole.join(k.to_string())).unwrap();
        }
        for (links, walked) in [(40, true), (41, false)] {
            let dir = whole.join(links.to_string()).join("record");
            assert_eq!(above_are_kept(&dir, true).is_ok(), walked, "{links}");
            #[cfg(target_os = "linux")]
            assert_eq!(std::fs::create_dir(&dir).is_ok(), walked, "{links}");
        }
        std::fs::remove_dir_all(&top).unwrap();
    }

    /// Which ids a user namespace's map holds: the whole machine's map holds
    /// every id, a sandbox that maps one user holds that one, and a line
    /// that cannot be read holds everything (the strict answer).
    #[test]
    fn a_namespace_map_says_which_owners_have_an_account() {
        let machine = "         0          0 4294967295\n";
        assert!(mapped(machine, 0) && mapped(machine, 65534) && mapped(machine, 12345));
        let one = "      1000       1000          1\n";
        assert!(mapped(one, 1000));
        assert!(!mapped(one, 0) && !mapped(one, 65534) && !mapped(one, 999) && !mapped(one, 1001));
        let container = "0 100000 65536\n";
        assert!(mapped(container, 0) && mapped(container, 65534) && mapped(container, 65535));
        assert!(!mapped(container, 65536));
        let two = "0 1000 1\n1 100000 65535\n";
        assert!(mapped(two, 0) && mapped(two, 1) && mapped(two, 65534));
        assert!(!mapped("", 0));
        assert!(mapped("not a map\n", 7));
        assert!(mapped("0 0\n", 7));
        // A count that would run past the last id does not wrap.
        assert!(mapped("1 0 18446744073709551615\n", u32::MAX));
        assert!(!mapped("1 0 18446744073709551615\n", 0));
    }

    /// The two ways to give a directory back to an
    /// owner who cannot open it, called by themselves: through `keep_again`
    /// a link or another account's directory at the name is refused before
    /// either is reached, so only a race would show what they ask.
    #[test]
    fn a_directory_is_given_back_only_if_it_is_this_account_s_and_no_link() {
        use std::os::unix::fs::{chown, symlink, MetadataExt, PermissionsExt};
        let say = |what: &str, why: &dyn std::fmt::Display| format!("{what} ({why})");
        let top = std::env::temp_dir().join(format!("om-private-back-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&top);
        std::fs::create_dir(&top).unwrap();
        let mode = |at: &std::path::Path| std::fs::metadata(at).unwrap().mode() & 0o7777;
        let shut = |name: &str| {
            let dir = top.join(name);
            std::fs::create_dir(&dir).unwrap();
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o077)).unwrap();
            dir
        };
        let (target, link, other) = (shut("target"), top.join("link"), shut("other"));
        symlink(&target, &link).unwrap();
        // An account that is not this one, also when the tests run as 12345.
        let them = if user() == Some(12345) { 12346 } else { 12345 };
        let another = chown(&other, Some(them), Some(them)).is_ok();
        if !another {
            let kind = if user() == Some(0) {
                "machine"
            } else {
                "not root"
            };
            eprintln!(
                "NOT CHECKED ({kind}): another account's directory is not given back to this \
                 one. The case needs a directory handed to another account, which root's \
                 capabilities do (scripts/ci/root_tests.sh)."
            );
        }
        type Way = fn(&std::path::Path, &Result<(), String>) -> Result<std::fs::File, String>;
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut ways: Vec<(&str, Way)> = vec![("by name", |dir, above| {
            by_name(dir, above, &|what, why| format!("{what} ({why})"))
        })];
        #[cfg(target_os = "linux")]
        ways.extend([
            (
                "by descriptor",
                (|dir, above| {
                    super::through("/proc/self/fd", dir, above, &|a, b| format!("{a} ({b})"))
                }) as Way,
            ),
            ("without proc", |dir, above| {
                super::through("/proc/none", dir, above, &|a, b| format!("{a} ({b})"))
            }),
        ]);
        for (way, give) in ways {
            assert!(give(&link, &Ok(())).is_err(), "{way}: a link was taken");
            assert_eq!(
                mode(&target),
                0o077,
                "{way}: a link at the name was followed"
            );
            if another {
                let refused = give(&other, &Ok(())).unwrap_err();
                assert!(refused.contains("another account"), "{way}: {refused}");
                assert_eq!(mode(&other), 0o077, "{way}: another account's was changed");
            }
            let own = shut(way);
            assert!(give(&own, &Ok(())).is_ok(), "{way}");
            assert_eq!(mode(&own), 0o700, "{way}");
        }
        // By name, only under directories no other account can change. By
        // descriptor no name is followed, so what stands above does not
        // stop it.
        let (left, above) = (shut("left"), Err("above".to_string()));
        let refused = by_name(&left, &above, &say).unwrap_err();
        assert!(
            refused.contains("left as it is") && refused.contains("above"),
            "{refused}"
        );
        assert_eq!(mode(&left), 0o077);
        #[cfg(target_os = "linux")]
        {
            // Refused by /proc is not without /proc: nothing is done by name.
            let file = top.join("file");
            std::fs::write(&file, b"").unwrap();
            let refused = super::through(file.to_str().unwrap(), &left, &Ok(()), &say);
            assert!(refused.unwrap_err().contains("left as it is"));
            assert_eq!(mode(&left), 0o077);
            let refused = super::through("/proc/none", &left, &above, &say).unwrap_err();
            assert!(refused.contains("left as it is"), "{refused}");
            assert_eq!(mode(&left), 0o077);
            assert!(super::through("/proc/self/fd", &left, &above, &say).is_ok());
            assert_eq!(mode(&left), 0o700);
        }
        // What this account still cannot open is given back before it goes.
        for shut in [&target, &other, &left] {
            let _ = std::fs::set_permissions(shut, std::fs::Permissions::from_mode(0o700));
        }
        std::fs::remove_dir_all(&top).unwrap();
    }
}
