//! A directory only its owner can enter (packet HARDEN-1).
//!
//! Provenance: written in this repository (2026-12-24, packet HARDEN-1,
//! ONE_MIND.md §8.4.48). No source file is carried.
//!
//! A run record, a relay record and a tap's output hold what clients sent
//! and what the model answered. The server made their directories with the
//! process's umask, which on most machines lets every local account list
//! and read them (threat model `evidence/review/sec-r22.txt`, gap 7).
//! [`keep`] sets a directory to mode 0700, so the files inside cannot be
//! reached by another account whatever their own modes are.
//!
//! What it does not do. It does not encrypt: the owner's account, root and
//! a backup read the record as before. It does not set the modes of the
//! files inside, which keep the umask; a copy made with `cp -r` or `tar`
//! to a place others can enter is readable there. On a system that is not
//! Unix there are no modes and nothing is done.

use std::path::Path;

/// The mode [`keep`] gives a directory: its owner may list, enter and write,
/// and nobody else may do anything.
pub const OWNER_ONLY: u32 = 0o700;

/// Sets `dir` to [`OWNER_ONLY`] if anybody else has any right on it, and
/// says what failed if that cannot be done: a record is not written where
/// other accounts can read it.
pub fn keep(dir: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let say = |what: &str, e: std::io::Error| {
            format!(
                "{}: {what}: {e}; a record holds what clients sent and is kept from other \
                 accounts (mode 0700)",
                dir.display()
            )
        };
        let mode = std::fs::metadata(dir)
            .map_err(|e| say("cannot read the directory's mode", e))?
            .permissions()
            .mode();
        if mode & 0o077 != 0 {
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(OWNER_ONLY))
                .map_err(|e| say("cannot close the directory to other accounts", e))?;
        }
    }
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn mode(dir: &Path) -> u32 {
        std::fs::metadata(dir).unwrap().permissions().mode() & 0o7777
    }

    #[test]
    fn private_a_directory_open_to_others_is_closed_and_a_closed_one_is_left() {
        let dir = std::env::temp_dir().join(format!("om-private-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for open in [0o755, 0o750, 0o701, 0o777] {
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(open)).unwrap();
            keep(&dir).unwrap();
            assert_eq!(mode(&dir), OWNER_ONLY, "from {open:o}");
        }
        // A directory nobody else can reach keeps the mode its owner gave it.
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o500)).unwrap();
        keep(&dir).unwrap();
        assert_eq!(mode(&dir), 0o500);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let gone = keep(&dir).unwrap_err();
        assert!(gone.contains("cannot read the directory's mode"), "{gone}");
    }
}
