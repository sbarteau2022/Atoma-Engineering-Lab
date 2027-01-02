//! Directories and files only their owner's account can reach.
//!
//! Provenance: written in this repository (2026-12-24, packet HARDEN-1,
//! ONE_MIND.md §8.4.48), first as the module `private` of `om-jail`. No
//! source file is carried. It is a crate of the base because the server's
//! records and the harness's runs are held to it alike, and neither may use
//! a crate of the other's part (ONE_MIND.md §3.3.1).
//!
//! A run's folder, a server's record and a sign-in log hold what clients
//! sent, what the model answered and who was refused. A mode alone does not
//! keep them: the directory may be another account's, the name a link, a new
//! directory open until it is closed, a directory above another account's to
//! rename, and an access list may give what the mode does not show.
//!
//! [`keep`] answers on the directory itself, through one descriptor, and
//! holds every directory on the way to it to a rule of its own. [`own`] holds
//! a name inside to the same, [`append_own`], [`new_own`], [`write_new_own`]
//! and [`read_own`] do it for a file, and [`random_32`] draws a secret.
//! [`read_regular`] reads a record any account may have written: a regular
//! file, no link, up to a bound.
//! [`keep_again`] closes again what a command may have opened; a process that
//! runs commands holds the directory from the start ([`hold`]), since a
//! command can take its name away. An owner with no account in this process's
//! user namespace is taken like root: nothing inside can act as it.
//!
//! What this does not do. It does not encrypt: the owner, root and a backup
//! read as before. [`keep`] sets no mode of the files inside a directory: the
//! directory keeps the others, so a copy made where they can enter is
//! readable there. What is written by name afterwards rests on the
//! directories above, which the same user can change. A directory above that
//! a group may write is not refused (on many systems every directory a user
//! makes is writable by a group of that user alone, and the rule cannot tell
//! such a group from a shared one): a record belongs under directories no
//! other account can write. On macOS the access lists of the directories
//! above are not read. The crate builds on Unix only.
#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

#[cfg(not(unix))]
compile_error!(
    "om-private builds on Unix only: without owners and modes it cannot keep a folder or a file \
     to one account, and it does not answer as if it had"
);

#[cfg(unix)]
mod file;
#[cfg(unix)]
mod folder;
#[cfg(unix)]
mod process;
#[cfg(unix)]
mod read;
#[cfg(unix)]
mod rights;

#[cfg(unix)]
pub use file::{append_own, new_own, own, read_own, sync_parent, write_new_own};
#[cfg(unix)]
pub use folder::{hold, keep, keep_again, keep_empty, would_keep, Again, Held, Lost, NotKept};
#[cfg(unix)]
pub use process::{hide_from_other_processes, random_32, user};
#[cfg(unix)]
pub use read::{open_regular, open_to_read, read_regular};

/// The mode a kept directory has: its owner may list, enter and write, and
/// nobody else may do anything.
pub const OWNER_ONLY: u32 = 0o700;

/// The mode [`append_own`] and [`new_own`] give a file they make;
/// [`append_own`] also sets it on a file others had a right on.
const OWNER_FILE: u32 = 0o600;

/// What [`keep`] or [`append_own`] found at the name.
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
#[cfg(unix)]
fn plain(path: &std::path::Path) -> std::path::PathBuf {
    path.components().collect()
}
