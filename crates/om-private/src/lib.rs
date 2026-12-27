//! Directories and files only their owner's account can reach.
//!
//! Provenance: written in this repository (2026-12-24, packet HARDEN-1,
//! ONE_MIND.md §8.4.48), first as the module `private` of `om-jail`. No
//! source file is carried. It is a crate of the base because the server's
//! records and the harness's runs are held to it alike, and neither may use
//! a crate of the other's part (ONE_MIND.md §3.3.1).
//!
//! A run's folder, a server's record and a sign-in log hold what clients
//! sent, what the model answered and who was refused. HARDEN-1 finding H-6
//! set their directories to mode 0700 with a check of the mode alone. The
//! independent review of that packet (2026-12-24, findings SE-2, SE-3, SE-4,
//! HC-1) showed what a mode alone does not say:
//! - whose the directory is: a 0700 directory of another account passed, and
//!   that account read everything written there (root writes anywhere);
//! - what the name is: a link at the name was followed, so the record went
//!   where the link's owner pointed it;
//! - when it was closed: a new directory stood open, at the umask, between
//!   being made and being closed.
//!
//! [`keep`] answers the three on the directory itself, through one open
//! descriptor: it is a directory and not a link, it belongs to this
//! process's user, it is not a shared (sticky) directory, and nobody else has
//! a right on it. A directory it makes is made closed. [`own`] holds a name
//! inside such a directory to the same rules before it is used, and
//! [`append_own`] opens a file of this account's own for appending.
//! [`read_own`] reads a file others may have no right on, such as a list of
//! who may sign in; [`new_own`] makes one, and [`random_32`] draws a secret
//! to put in it (packet GATE). [`write_new_own`] writes such a file whole and
//! durably, or leaves nothing at the name.
//!
//! The second review (2026-12-24, findings SP-1 and SP-2) showed the fourth
//! thing: where the directory stands. An account that can write a directory
//! above it renames the closed directory away and puts its own at the name,
//! and every later write by name goes there. So [`keep`] first holds every
//! directory it passes on the way to the name, links followed, to one rule:
//! it is this account's or root's, and it is not writable by every account
//! unless its sticky bit keeps each name there for its owner. An owner that
//! has no account in this process's user namespace (a sandbox that maps one
//! user shows the machine's own directories that way) is taken like root:
//! nothing inside the namespace can act as it, and what is outside the
//! namespace is outside what this rule can see. [`keep_again`]
//! is the rule for a directory this process kept and then used: a command it
//! ran may have changed the mode, and the directory is closed again whatever
//! the mode says. It asks by name, and a command can take the name away from
//! this process. So a process that runs commands holds the directory itself
//! from the start ([`hold`]), and closes it through what it holds
//! ([`Held::keep_again`]).
//!
//! What this does not do. It does not encrypt: the owner's account, root and
//! a backup read the record as before. [`keep`] does not set the modes of the
//! files inside a directory: a file keeps the umask unless it is made by
//! [`append_own`] or [`new_own`]. The directory is what keeps the others, so a
//! copy made where others can enter is readable there. [`keep`] hands back no
//! descriptor ([`hold`] does): what is written afterwards by name is kept by
//! the rule on the directories above. A directory
//! above that a group may write is not refused (on many systems every
//! directory a user makes is writable by a group of that user alone, and
//! the rule cannot tell such a group from a shared one): a record belongs
//! under directories no other account can write. On a system that is not
//! Unix there are no owners or modes: the directory or file is made, nothing
//! is checked, and the answer says only whether it was made.

use std::path::{Path, PathBuf};

/// The mode a kept directory has: its owner may list, enter and write, and
/// nobody else may do anything.
pub const OWNER_ONLY: u32 = 0o700;

/// The mode [`append_own`] and [`new_own`] give a file they make;
/// [`append_own`] also sets it on a file others had a right on.
pub const OWNER_FILE: u32 = 0o600;

/// What [`keep`] or [`append_own`] found at the name. On a system that is
/// not Unix nothing is checked, and the answer says only whether the
/// directory or file was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kept {
    /// Nothing was there: it was made, closed from the start.
    Made,
    /// This account's, and others had a right on it: closed now. What it
    /// held could be read meanwhile, and an account that opened it then
    /// still holds it open.
    Closed,
    /// This account's, and nobody else had a right on it.
    Stood,
}

/// `path` without what makes the last name ambiguous: a trailing separator
/// makes the system follow a link there whatever it is told.
fn plain(path: &Path) -> PathBuf {
    path.components().collect()
}

/// Makes `dir` a directory only this process's account can reach, or says
/// why it cannot be: a record is not written where another account can read
/// it. Every refusal that needs no change comes first. The directories above
/// it must each be this account's or root's and not writable by every
/// account (a sticky one may be: `/tmp`); a refusal names the one that is
/// not. Missing, `dir` is made with [`OWNER_ONLY`], and the missing
/// directories above it for their owner alone to write (mode 0755 less the
/// umask, whatever the umask allows). Standing, it must be a directory (a
/// link is refused, not followed), belong to this process's user, carry no
/// sticky bit and not be the root directory, which stands above every
/// account's files; any right of group or others is then taken away. One
/// its owner cannot open is left as it is, and refused if group or others
/// have a right on it: giving an owner's rights back is [`keep_again`]'s. A
/// directory this call made and then has to refuse is removed again; the
/// directories it made above that one stay (empty, and for their owner
/// alone to write). A link on the way is followed as the system follows it,
/// and must itself be this account's or root's: a link is its owner's to
/// point somewhere else.
pub fn keep(dir: &Path) -> Result<Kept, String> {
    imp::keep(&plain(dir), false, false)
}

/// What [`keep`] would answer for `dir` as it stands, with nothing made and
/// nothing changed: [`Kept::Made`] for a name nothing stands at,
/// [`Kept::Closed`] for a directory `keep` would close, [`Kept::Stood`] for
/// one it would leave as it is, and `keep`'s own refusal for one it would
/// refuse. For a caller that keeps several directories and has to refuse
/// before it changes the first of them (third pass of the second review: a
/// run refused for one directory in its folder had already closed others,
/// and which ones depended on the order the folder was listed in). What is
/// looked at can change before it is kept; `keep` answers again then. Not
/// foreseen is what only the system can say when `keep` acts: whether a
/// directory can be made (a directory above that this account cannot write)
/// and whether its mode can be set (a directory marked immutable). `keep`
/// can still fail there with the system's own error.
pub fn would_keep(dir: &Path) -> Result<Kept, String> {
    imp::keep(&plain(dir), false, true)
}

/// [`keep`] for a directory this process kept when it began and has used
/// since (second review, findings HV2-1 and HV2-3). A command the process ran
/// as the same user can change the directory's mode, which no jail governs:
/// open it to others, set its sticky bit, or take its owner's own rights
/// away. The directory is this account's own, so it is closed again whatever
/// its mode says: [`Kept::Closed`] when the mode had to be changed,
/// [`Kept::Stood`] when it had not, [`Kept::Made`] when the directory was
/// gone and was made again. Still refused: a link at the name, what is not a
/// directory, another account's directory, and a directory above it that
/// another account can change. That last refusal comes after the directory
/// itself is closed, also when its owner could not open it. It comes first
/// where nothing stands at the name: there is nothing of this process's to
/// close, and nothing is made. Refused too, and never closed: the root
/// directory. Two refusals leave the directory as it is, open if a command
/// opened it, and the caller has to say so (final review, 2026-12-24). Its
/// owner cannot enter a directory above it, so the name cannot be looked at
/// ([`Held::keep_again`] closes that one). And its owner cannot open it where no
/// descriptor can be had without a right to read (a system that is not
/// Linux, or no `/proc`) while another account can change a directory
/// above it: there the mode would be set by name, and a name can be a link.
pub fn keep_again(dir: &Path) -> Result<Kept, String> {
    imp::keep(&plain(dir), true, false)
}

/// A directory this process keeps, held by a descriptor from when it was
/// taken ([`hold`]). The descriptor stays on the directory whatever a
/// command does to its name, its mode or the directories above it, and no
/// program this process starts inherits it.
#[derive(Debug)]
pub struct Held {
    dir: PathBuf,
    handle: imp::Handle,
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
    let kept = imp::keep(&dir, false, false)?;
    let (handle, found) = imp::hold(&dir)?;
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

    /// [`keep_again`] for a directory this process holds. The directory is
    /// closed first, through the descriptor, whatever became of its name;
    /// then the name is asked. A command that opens the directory and takes
    /// its owner's right to enter the one above it kept the by-name rule
    /// from looking, and the directory stayed open to other accounts (final
    /// review, 2026-12-24, J-12). A name that holds another directory than
    /// the one held is refused ([`Lost::Name`]).
    pub fn keep_again(&mut self) -> Result<Again, Lost> {
        let by_hand = imp::close_held(&self.dir, &self.handle).map_err(Lost::Open)?;
        let was_open = by_hand == Kept::Closed;
        let lost = |why| Lost::Name { was_open, why };
        let by_name = imp::keep(&self.dir, true, false).map_err(lost)?;
        if by_name == Kept::Made {
            self.handle = imp::hold(&self.dir).map_err(lost)?.0;
            return Ok(Again::Made { was_open });
        }
        imp::same(&self.dir, &self.handle).map_err(lost)?;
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
    /// [`Held::keep_again`] answers [`Again::Made`]. `None` where the system
    /// has no such path (a system that is not Linux, or no `/proc`).
    pub fn way(&self) -> Option<PathBuf> {
        imp::way(&self.handle)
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
/// missing directory is one that somebody took away (second review, SP-10).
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

/// Holds a name that is about to be used inside a kept directory to the
/// directory's rules: if anything stands at `path` it is a directory or a
/// regular file, not a link, it belongs to this process's user, and a file
/// has no second name. A name nothing stands at passes. An entry planted
/// while the directory was open to others is refused here instead of being
/// written through: a second name (hard link) for a file of this account's
/// keeps this account as its owner, and what is written through it changes
/// the other file (second review, SP-6).
pub fn own(path: &Path) -> Result<(), String> {
    imp::own(&plain(path))
}

/// Opens `path` for appending as a file of this account's own: made with
/// [`OWNER_FILE`] if nothing is there. Refused: a link (not followed), what
/// is not a regular file, a file with a second name, and a file of another
/// account, which could read or rewrite what is appended. A file of this
/// account's that others have a right on is closed to them, and the answer
/// says so ([`Kept::Closed`]): a file is closed by its mode only to those
/// who open it afterwards, so a file that stood open, for however short a
/// time, may be held open by another account that then reads all that is
/// appended. A file this function makes never stands open
/// ([`Kept::Made`]).
pub fn append_own(path: &Path) -> Result<(std::fs::File, Kept), String> {
    imp::append_own(&plain(path))
}

/// Reads `path`, at most `max` bytes, as a file nobody else could have
/// written or can read: a regular file and no link, this account's own, with
/// no second name and no right for group or others. Unlike [`append_own`] it
/// closes nothing: a file that stood open may have been read or changed
/// already, and only the person who left it open can say. The bytes are read
/// into one buffer that never moves, so a caller that overwrites it leaves no
/// other copy of them.
pub fn read_own(path: &Path, max: usize) -> Result<Vec<u8>, String> {
    let path = plain(path);
    let say =
        |what: &str, why: &dyn std::fmt::Display| format!("{}: {what} ({why})", path.display());
    let mut file = imp::open_own(&path)?;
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

/// Makes the file `path`, closed to every other account from the start
/// ([`OWNER_FILE`]), to write what is not meant for them. Refused if anything
/// stands at the name, a link too.
pub fn new_own(path: &Path) -> std::io::Result<std::fs::File> {
    imp::new_own(&plain(path))
}

/// Writes `bytes` to the new file `path` ([`new_own`]) whole and durably, or
/// leaves nothing there: the file is synced, then on Unix the directory it
/// stands in, which holds its name; without that a power cut can lose a file
/// reported as written. If the write or either sync fails, the file this call
/// made is removed, so the next try finds the name free. A name already taken
/// is refused ([`std::io::ErrorKind::AlreadyExists`]) and left as it is. On a
/// system that is not Unix a directory cannot be opened to be synced through
/// the standard library: the file is synced, and its name is left to the file
/// system. A process killed part of the way leaves a part file.
pub fn write_new_own(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let path = plain(path);
    let mut file = imp::new_own(&path)?;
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

#[cfg(unix)]
fn sync_parent(path: &Path) -> std::io::Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    std::fs::File::open(parent)?.sync_all()
}

#[cfg(not(unix))]
fn sync_parent(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

/// 32 bytes of the operating system's random source (`/dev/urandom`, which
/// must open as a character device: a plain file put at that name would give
/// a secret somebody chose). Where there is none it is an error, and nothing
/// is made up.
pub fn random_32() -> Result<[u8; 32], String> {
    imp::random_32()
}

/// Makes this process's memory and environment unreadable to other
/// processes of the same user, through `/proc` and `ptrace` alike
/// (`PR_SET_DUMPABLE` 0), and says so if the system refuses. A process that
/// holds a credential calls this first. It is not a boundary against root:
/// a process with CAP_SYS_PTRACE reads another's memory whatever this says.
/// It ends at `exec`, so every process sets it for itself. The answer is
/// whether the process is hidden now: where the system has no such switch
/// (every system but Linux) nothing is done and the answer is `false`, so
/// that no record says a token is out of reach when it is not (second
/// review, HV2-7).
pub fn hide_from_other_processes() -> Result<bool, String> {
    imp::hide_from_other_processes()
}

/// The user this process acts as, where the system has users.
pub fn user() -> Option<u32> {
    imp::user()
}

#[cfg(unix)]
mod imp {
    use super::{Kept, OWNER_FILE, OWNER_ONLY};
    use std::fs::{File, OpenOptions, Permissions};
    use std::io::ErrorKind;
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::path::Path;

    const WHY_DIR: &str = "what is written here holds what clients sent and what the model \
                           answered, and is kept from other accounts (mode 0700, this \
                           account's own directory)";
    const WHY_FILE: &str = "this file is this account's own record (mode 0600)";
    /// Makes a refusal from what was found and why.
    type Say<'a> = &'a dyn Fn(&str, &dyn std::fmt::Display) -> String;

    #[allow(unsafe_code)]
    fn euid() -> u32 {
        // SAFETY: geteuid reads the caller's effective user id and cannot fail.
        unsafe { libc::geteuid() }
    }

    pub fn user() -> Option<u32> {
        Some(euid())
    }

    #[cfg(target_os = "linux")]
    #[allow(unsafe_code)]
    pub fn hide_from_other_processes() -> Result<bool, String> {
        // SAFETY: prctl with these arguments only clears the caller's
        // dumpable flag.
        let set = unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) };
        if set != 0 {
            return Err(format!(
                "cannot keep this process's memory from other processes \
                 (prctl PR_SET_DUMPABLE 0: {}); a sandbox or a system-call filter around \
                 this process refuses the call, and it has to allow it",
                std::io::Error::last_os_error()
            ));
        }
        Ok(true)
    }

    #[cfg(not(target_os = "linux"))]
    pub fn hide_from_other_processes() -> Result<bool, String> {
        Ok(false)
    }

    fn others(mode: u32) -> u32 {
        mode & 0o077
    }

    const STICKY: u32 = 0o1000;

    /// Whether `uid` has an account in the user namespace whose map is
    /// `map` (the text of `/proc/self/uid_map`: lines of first id inside,
    /// first id outside, count). A line that cannot be read counts as
    /// holding it, which is the strict answer.
    pub(super) fn mapped(map: &str, uid: u32) -> bool {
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

    /// One directory on the way to a kept name: this account's or root's,
    /// and not writable by every account unless its sticky bit keeps each
    /// name in it for the name's owner.
    fn above_is_kept(above: &Path, found: &std::fs::Metadata) -> Result<(), String> {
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
        Ok(())
    }

    /// Second review, finding SP-1. Walks the way to `dir` from the root as
    /// the system does, links followed, and holds every directory it passes
    /// to [`above_is_kept`]: the directories above the name, the directory a
    /// link stands in and the directories its target passes. The last name
    /// is [`keep`]'s own. What does not stand yet is not looked at: this
    /// process makes it, below directories that were. A link is held to the
    /// owner rule itself (review of the second round's fixes, 2026-12-24):
    /// in a shared directory whose sticky bit keeps each name for its owner,
    /// a link of another account's passed the rule on directories, and that
    /// account then pointed it at a directory of its own.
    fn above_are_kept(dir: &Path) -> Result<(), String> {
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
                Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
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
            if !found.is_dir() {
                // Not a directory: making the directory below it fails on
                // this name and says so.
                return Ok(());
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

    /// The descriptor of a held directory.
    pub type Handle = File;

    fn about(dir: &Path) -> impl Fn(&str, &dyn std::fmt::Display) -> String + '_ {
        move |what, why| format!("{}: {what} ({why}); {WHY_DIR}", dir.display())
    }

    /// Opens a kept directory to hold it, and holds what was opened to the
    /// rules of [`keep`].
    pub fn hold(dir: &Path) -> Result<(Handle, Kept), String> {
        let say = about(dir);
        let handle = open_directory(dir).map_err(|e| say("cannot open the directory", &e))?;
        let kept = on_descriptor(&handle, false, false, false, false, &say)?;
        Ok((handle, kept))
    }

    /// Closes a held directory through its descriptor.
    pub fn close_held(dir: &Path, handle: &Handle) -> Result<Kept, String> {
        on_descriptor(handle, false, true, false, false, &about(dir))
    }

    /// The directory `/proc` gives for a descriptor, looked at before it is
    /// handed out.
    #[cfg(target_os = "linux")]
    pub fn way(handle: &Handle) -> Option<std::path::PathBuf> {
        let fd = std::os::fd::AsRawFd::as_raw_fd(handle);
        let way = std::path::PathBuf::from(format!("/proc/self/fd/{fd}"));
        let (there, held) = (std::fs::metadata(&way).ok()?, handle.metadata().ok()?);
        ((there.dev(), there.ino()) == (held.dev(), held.ino())).then_some(way)
    }

    #[cfg(not(target_os = "linux"))]
    pub fn way(_handle: &Handle) -> Option<std::path::PathBuf> {
        None
    }

    /// Whether the name still holds the held directory.
    pub fn same(dir: &Path, handle: &Handle) -> Result<(), String> {
        let say = about(dir);
        let held = handle
            .metadata()
            .map_err(|e| say("cannot read the held directory", &e))?;
        let named =
            std::fs::symlink_metadata(dir).map_err(|e| say("cannot look at the name", &e))?;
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
    pub fn keep(dir: &Path, again: bool, look: bool) -> Result<Kept, String> {
        let say = about(dir);
        if dir.as_os_str().is_empty() {
            return Err(say("no directory is named", &"an empty path"));
        }
        let reason = above_are_kept(dir);
        let above = reason.clone().map_err(|why| {
            say(
                "a directory above it can be changed by another account, which could put a \
                 directory of its own at this name",
                &format_args!("{why}; name a directory under directories of this account's own"),
            )
        });
        // At the start a refusal changes nothing. At the end the directory
        // is this process's own and is closed first, whatever stands above.
        if !again {
            above.clone()?;
        }
        let made = match std::fs::symlink_metadata(dir) {
            Ok(_) => false,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                if look {
                    return Ok(Kept::Made);
                }
                // Nothing stands at the name, so nothing of this process's
                // is to be closed first: at the end too, the refusal for a
                // directory above comes before anything is made.
                above.clone()?;
                if let Some(above) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
                    // Second review, SP-2: never with a right to write for
                    // group or others, whatever the umask would give.
                    std::fs::DirBuilder::new()
                        .recursive(true)
                        .mode(0o755)
                        .create(above)
                        .map_err(|e| say("cannot make the directory above it", &e))?;
                }
                match std::fs::DirBuilder::new().mode(OWNER_ONLY).create(dir) {
                    Ok(()) => true,
                    // Made by someone else in the meantime: it is checked as
                    // a directory that stood.
                    Err(e) if e.kind() == ErrorKind::AlreadyExists => false,
                    Err(e) => return Err(say("cannot make the directory", &e)),
                }
            }
            Err(e) => return Err(say("cannot look at the name", &e)),
        };
        let kept = closed(dir, made, again, look, &reason, &say);
        if made && kept.is_err() {
            // Second review, SP-11: a directory this call made and has to
            // refuse is empty and is taken away again. The directories the
            // call made above it stay: empty, for their owner alone to
            // write.
            let _ = std::fs::remove_dir(dir);
        }
        let kept = kept?;
        above?;
        Ok(kept)
    }

    /// The part of [`keep`] that answers on the directory itself. One
    /// descriptor, opened without following a link, answers every question
    /// and takes the change of mode: what is checked is what is changed,
    /// whatever happens to the name meanwhile. `above` is what the rule on
    /// the directories above answered, in its own words.
    fn closed(
        dir: &Path,
        made: bool,
        again: bool,
        look: bool,
        above: &Result<(), String>,
        say: Say<'_>,
    ) -> Result<Kept, String> {
        let shared = || {
            say(
                "the directory is a shared one (its sticky bit is set) and is not taken from \
                 the accounts that share it",
                &"name a directory of its own inside it",
            )
        };
        let handle = match open_directory(dir) {
            Ok(handle) => handle,
            Err(e) => {
                let named = std::fs::symlink_metadata(dir)
                    .map_err(|e| say("cannot look at the name", &e))?;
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
                    // A command took its owner's own rights away (`chmod
                    // 077 .`), which also keeps the owner from opening it.
                    // It is given back on a descriptor that needs no right
                    // to read, and then closed first like any other,
                    // whatever stands above it. Where there is no such
                    // descriptor its mode is set by name, and only under
                    // directories no other account can change: a change by
                    // name follows a link (reviews of the fixes, 2026-12-24).
                    let handle = given_back(dir, above, say)?;
                    return on_descriptor(&handle, false, true, true, false, say);
                }
                if named.mode() & STICKY != 0 {
                    return Err(shared());
                }
                // A directory of this account's own that its mode keeps even
                // from its owner's reading is closed to everyone else too.
                if others(named.mode()) == 0 {
                    return Ok(Kept::Stood);
                }
                return Err(say("cannot open the directory", &e));
            }
        };
        on_descriptor(&handle, made, again, false, look, say)
    }

    /// What a descriptor has to show before the mode is set through it: a
    /// directory, this account's own, and not the root directory.
    fn its_own(handle: &File, say: Say<'_>) -> Result<std::fs::Metadata, String> {
        let found = handle
            .metadata()
            .map_err(|e| say("cannot read the directory's owner and mode", &e))?;
        this_account_s(found, say)
    }

    /// [`its_own`] on what was read of a directory, by descriptor or by name.
    fn this_account_s(found: std::fs::Metadata, say: Say<'_>) -> Result<std::fs::Metadata, String> {
        if !found.is_dir() {
            return Err(say("the name is not a directory", &"not a directory"));
        }
        if found.uid() != euid() {
            return Err(say(
                "the directory belongs to another account, which could read what is written \
                 here or open the directory again",
                &format_args!(
                    "owner uid {}, this process uid {}; name a directory of this account's own",
                    found.uid(),
                    euid()
                ),
            ));
        }
        // The root directory stands above every account's files: closed, it
        // shuts every other account out of the machine (a test run as uid
        // 0 did exactly that, 2026-12-24).
        if std::fs::metadata("/")
            .is_ok_and(|top| (top.dev(), top.ino()) == (found.dev(), found.ino()))
        {
            return Err(say(
                "the directory is the root directory, which is not closed to the other \
                 accounts of the machine",
                &"name a directory of its own",
            ));
        }
        Ok(found)
    }

    /// A descriptor to read a directory its owner cannot open, once its
    /// owner's rights are given back. The first descriptor needs no right to
    /// read and follows no link (`O_PATH`); the mode is set, and the
    /// directory opened, through that descriptor (`/proc/self/fd`), so the
    /// directory asked is the one changed and no name is followed. Without
    /// `/proc` the way is [`by_name`]. Each refusal says whether the
    /// directory was left as it is.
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

    /// [`given_back`] where no descriptor can be had without a right to read
    /// (a system that is not Linux, or no `/proc`): the mode is set by name.
    /// A change by name follows a link, so it is made only where no other
    /// account can change a directory above the name, and after the name was
    /// looked at once more. Elsewhere the directory is refused and left as
    /// it is (final review, 2026-12-24: without this way a folder a command
    /// had opened stayed open on such a system).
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
        this_account_s(named.map_err(|e| say("cannot look at the name", &e))?, say)?;
        std::fs::set_permissions(dir, Permissions::from_mode(OWNER_ONLY)).map_err(|e| {
            say(
                "cannot give the directory back to its owner; it is left as it is",
                &e,
            )
        })?;
        open_directory(dir).map_err(|e| say("cannot open the directory", &e))
    }

    /// `changed` says the owner's rights were given back on the way here;
    /// `look` stops before the mode would be set.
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
        let as_it_should_be = if again {
            // Whatever a command of this process did to it: no right for
            // others, no sticky bit, and its owner's own rights whole.
            others(mode) == 0 && mode & STICKY == 0 && mode & 0o700 == 0o700
        } else {
            if mode & STICKY != 0 {
                return Err(say(
                    "the directory is a shared one (its sticky bit is set) and is not taken \
                     from the accounts that share it",
                    &"name a directory of its own inside it",
                ));
            }
            others(mode) == 0
        };
        if as_it_should_be {
            return Ok(match (made, changed) {
                (true, _) => Kept::Made,
                (false, true) => Kept::Closed,
                (false, false) => Kept::Stood,
            });
        }
        if look {
            return Ok(Kept::Closed);
        }
        handle
            .set_permissions(Permissions::from_mode(OWNER_ONLY))
            .map_err(|e| say("cannot close the directory to other accounts", &e))?;
        let now = handle
            .metadata()
            .map_err(|e| say("cannot read the directory's mode again", &e))?;
        if others(now.mode()) != 0 || now.mode() & STICKY != 0 {
            return Err(say(
                "the directory is still open to other accounts after its mode was set",
                &format_args!("mode {:o}", now.mode() & 0o7777),
            ));
        }
        Ok(Kept::Closed)
    }

    pub fn own(path: &Path) -> Result<(), String> {
        let found = match std::fs::symlink_metadata(path) {
            Ok(found) => found,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(format!("{}: cannot look at the name ({e})", path.display())),
        };
        if found.file_type().is_symlink() {
            return Err(format!(
                "{}: the name is a link, and what is written here is not written through a \
                 link; remove it or name another directory",
                path.display()
            ));
        }
        if found.uid() != euid() {
            return Err(format!(
                "{}: it belongs to another account (owner uid {}, this process uid {}), which \
                 could read or change what is written here; remove it or name another directory",
                path.display(),
                found.uid(),
                euid()
            ));
        }
        if !found.is_dir() && !found.is_file() {
            return Err(format!(
                "{}: it is neither a directory nor a regular file (a pipe, a socket or a \
                 device), and what is written here is kept on a disk; remove it or name \
                 another directory",
                path.display()
            ));
        }
        if found.is_file() && found.nlink() != 1 {
            return Err(format!(
                "{}: the file has a second name ({} names), so what is written through this \
                 one changes the file the other name shows; remove it or name another directory",
                path.display(),
                found.nlink()
            ));
        }
        Ok(())
    }

    pub fn random_32() -> Result<[u8; 32], String> {
        use std::os::unix::fs::FileTypeExt;
        let cannot = |e| format!("cannot read 32 bytes of /dev/urandom ({e}); none are invented");
        let mut source = File::open("/dev/urandom").map_err(cannot)?;
        let kind = source.metadata().map_err(cannot)?.file_type();
        if !kind.is_char_device() {
            return Err(format!(
                "/dev/urandom is not a character device ({kind:?}); nothing is drawn from it"
            ));
        }
        let mut drawn = [0; 32];
        std::io::Read::read_exact(&mut source, &mut drawn).map_err(cannot)?;
        Ok(drawn)
    }

    pub fn new_own(path: &Path) -> std::io::Result<File> {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(OWNER_FILE)
            .open(path)
    }

    /// Opens a file for [`super::read_own`]. The descriptor decides: no link
    /// is followed at the name, and a pipe there does not hold the open.
    pub fn open_own(path: &Path) -> Result<File, String> {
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
        let found = file
            .metadata()
            .map_err(|e| say("cannot read the file's owner and mode", &e))?;
        if !found.is_file() {
            return Err(say(
                "not a regular file",
                &"a directory, a pipe or a device",
            ));
        }
        if found.uid() != euid() {
            return Err(say(
                "the file belongs to another account, which can change what it says",
                &format_args!("owner uid {}, this process uid {}", found.uid(), euid()),
            ));
        }
        if others(found.mode()) != 0 {
            return Err(say(
                "other accounts have a right on the file; see who could read or change it, \
                 then close it (chmod 600)",
                &format_args!("mode {:o}", found.mode() & 0o7777),
            ));
        }
        if found.nlink() != 1 {
            return Err(say(
                "the file has a second name, by which it can be changed or kept",
                &format_args!("{} names", found.nlink()),
            ));
        }
        Ok(file)
    }

    pub fn append_own(path: &Path) -> Result<(File, Kept), String> {
        let say = |what: &str, why: &dyn std::fmt::Display| {
            format!("{}: {what} ({why}); {WHY_FILE}", path.display())
        };
        // A link would put the record where its name does not say, and a
        // device takes every byte and keeps none. Looked at before the open
        // so that no device is opened; held again on the descriptor below.
        let absent = match std::fs::symlink_metadata(path) {
            Ok(named) if !named.is_file() => {
                return Err(say(
                    "not a regular file (a link, a directory or a device)",
                    &"a record is a file of its own",
                ));
            }
            Ok(_) => false,
            Err(e) if e.kind() == ErrorKind::NotFound => true,
            Err(e) => return Err(say("cannot look at the name", &e)),
        };
        let file = OpenOptions::new()
            .append(true)
            .create(true)
            .mode(OWNER_FILE)
            // No link is followed at the name, and a pipe put there since
            // the look above fails the open instead of holding it.
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
            .map_err(|e| {
                if e.raw_os_error() == Some(libc::ELOOP) {
                    say(
                        "not a regular file (a link, a directory or a device)",
                        &"a record is a file of its own",
                    )
                } else {
                    say("cannot open the file", &e)
                }
            })?;
        let found = file
            .metadata()
            .map_err(|e| say("cannot read the file's owner and mode", &e))?;
        if !found.is_file() {
            return Err(say(
                "not a regular file (a link, a directory or a device)",
                &"a record is a file of its own",
            ));
        }
        if found.uid() != euid() {
            return Err(say(
                "the file belongs to another account, which could read or rewrite what is \
                 appended",
                &format_args!(
                    "owner uid {}, this process uid {}; name a file of this account's own",
                    found.uid(),
                    euid()
                ),
            ));
        }
        if found.nlink() != 1 {
            return Err(say(
                "the file has a second name, so removing this one would not remove the record",
                &format_args!("{} names", found.nlink()),
            ));
        }
        // What the descriptor shows decides the answer, not what the name
        // showed: a file that has a right for others stood open, whoever
        // made it and whenever.
        if others(found.mode()) != 0 {
            file.set_permissions(Permissions::from_mode(OWNER_FILE))
                .map_err(|e| say("cannot close the file to other accounts", &e))?;
            // Read again, as for a directory: a file system that keeps no
            // modes takes the call and shows the same rights afterwards,
            // and the answer must not say closed for a file that is not.
            let now = file
                .metadata()
                .map_err(|e| say("cannot read the file's mode again", &e))?;
            if others(now.mode()) != 0 {
                return Err(say(
                    "the file is still open to other accounts after its mode was set; this \
                     file system may not keep modes",
                    &format_args!("mode {:o}", now.mode() & 0o7777),
                ));
            }
            return Ok((file, Kept::Closed));
        }
        Ok((file, if absent { Kept::Made } else { Kept::Stood }))
    }
}

#[cfg(not(unix))]
mod imp {
    use super::Kept;
    use std::fs::{File, OpenOptions};
    use std::path::Path;

    pub fn user() -> Option<u32> {
        None
    }

    pub fn hide_from_other_processes() -> Result<bool, String> {
        Ok(false)
    }

    pub fn keep(dir: &Path, _again: bool, look: bool) -> Result<Kept, String> {
        if dir.as_os_str().is_empty() {
            return Err("no directory is named (an empty path)".to_string());
        }
        if dir.is_dir() {
            return Ok(Kept::Stood);
        }
        if look {
            return Ok(Kept::Made);
        }
        std::fs::create_dir_all(dir)
            .map(|()| Kept::Made)
            .map_err(|e| format!("{}: cannot make the directory ({e})", dir.display()))
    }

    /// Nothing to hold: there is no mode to close.
    pub type Handle = ();

    pub fn hold(_dir: &Path) -> Result<(Handle, Kept), String> {
        Ok(((), Kept::Stood))
    }

    pub fn close_held(_dir: &Path, (): &Handle) -> Result<Kept, String> {
        Ok(Kept::Stood)
    }

    pub fn way((): &Handle) -> Option<std::path::PathBuf> {
        None
    }

    pub fn same(_dir: &Path, (): &Handle) -> Result<(), String> {
        Ok(())
    }

    pub fn own(_path: &Path) -> Result<(), String> {
        Ok(())
    }

    pub fn open_own(path: &Path) -> Result<File, String> {
        File::open(path).map_err(|e| format!("{}: cannot open the file ({e})", path.display()))
    }

    pub fn new_own(path: &Path) -> std::io::Result<File> {
        OpenOptions::new().write(true).create_new(true).open(path)
    }

    pub fn random_32() -> Result<[u8; 32], String> {
        Err("this system has no /dev/urandom; nothing is made up in its place".to_string())
    }

    pub fn append_own(path: &Path) -> Result<(File, Kept), String> {
        let stood = path.exists();
        OpenOptions::new()
            .append(true)
            .create(true)
            .open(path)
            .map(|file| (file, if stood { Kept::Stood } else { Kept::Made }))
            .map_err(|e| format!("{}: cannot open the file ({e})", path.display()))
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::{empty_after, holds_something, imp::mapped, Kept, NotKept};

    /// Second review, SP-10: a directory that is gone once it was kept is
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
        std::fs::remove_dir_all(&gone).unwrap();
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

    /// Final review, 2026-12-24. The two ways to give a directory back to an
    /// owner who cannot open it, called by themselves: through `keep_again`
    /// a link or another account's directory at the name is refused before
    /// either is reached, so only a race would show what they ask.
    #[test]
    fn a_directory_is_given_back_only_if_it_is_this_account_s_and_no_link() {
        use super::imp::by_name;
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
        let them = if super::user() == Some(12345) {
            12346
        } else {
            12345
        };
        let another = chown(&other, Some(them), Some(them)).is_ok();
        if !another {
            let kind = if super::user() == Some(0) {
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
        let mut ways: Vec<(&str, Way)> = vec![("by name", |dir, above| {
            by_name(dir, above, &|what, why| format!("{what} ({why})"))
        })];
        #[cfg(target_os = "linux")]
        ways.extend([
            (
                "by descriptor",
                (|dir, above| {
                    super::imp::through("/proc/self/fd", dir, above, &|a, b| format!("{a} ({b})"))
                }) as Way,
            ),
            ("without proc", |dir, above| {
                super::imp::through("/proc/none", dir, above, &|a, b| format!("{a} ({b})"))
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
            let refused = super::imp::through("/proc/none", &left, &above, &say).unwrap_err();
            assert!(refused.contains("left as it is"), "{refused}");
            assert_eq!(mode(&left), 0o077);
            assert!(super::imp::through("/proc/self/fd", &left, &above, &say).is_ok());
            assert_eq!(mode(&left), 0o700);
        }
        // What this account still cannot open is given back before it goes.
        for shut in [&target, &other, &left] {
            let _ = std::fs::set_permissions(shut, std::fs::Permissions::from_mode(0o700));
        }
        std::fs::remove_dir_all(&top).unwrap();
    }
}
