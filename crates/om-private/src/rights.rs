//! Whose a folder or file is, who besides its owner has a right on it, and
//! closing it to them: the one place that asks, for folders and files alike.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of
//! om-private).

use std::fs::{File, Metadata, Permissions};
use std::io;
use std::os::unix::fs::{MetadataExt, PermissionsExt};

/// The sticky bit: a shared directory.
pub const STICKY: u32 = 0o1000;

#[allow(unsafe_code)]
pub fn euid() -> u32 {
    // SAFETY: geteuid reads the caller's effective user id and cannot fail.
    unsafe { libc::geteuid() }
}

/// The rights a mode gives the group and others.
pub fn others(mode: u32) -> u32 {
    mode & 0o077
}

/// This account's and, if it is a file, under one name only: what is written
/// through a second name changes the file the other one shows. Otherwise
/// what is wrong, and what was found.
pub fn this_account_s(found: &Metadata) -> Result<(), (&'static str, String)> {
    if found.uid() != euid() {
        return Err((
            "it belongs to another account, which could read or change what is written in it",
            format!("owner uid {}, this process uid {}", found.uid(), euid()),
        ));
    }
    if found.is_file() && found.nlink() != 1 {
        return Err((
            "the file has a second name",
            format!("{} names", found.nlink()),
        ));
    }
    Ok(())
}

/// Whether anyone but the owner has a right on what `file` is open on: by its
/// mode, or on macOS by its access list, which the mode does not show. (On
/// Linux the mask of an access list shows in the group bits.)
pub fn open_to_others(file: &File, found: &Metadata) -> io::Result<bool> {
    Ok(others(found.mode()) != 0 || acl::allows(file)?)
}

/// Sets `mode` (no right for group or others, no sticky bit) through the
/// descriptor, takes an access list away, and reads both again: a file system
/// that keeps no modes takes the call and shows the same rights afterwards,
/// and the answer must not say closed for what is not.
pub fn close(file: &File, mode: u32) -> Result<(), (&'static str, String)> {
    let said = |what: &'static str| move |e: io::Error| (what, e.to_string());
    file.set_permissions(Permissions::from_mode(mode))
        .map_err(said("cannot close it to other accounts"))?;
    acl::clear(file).map_err(said("cannot take its access list away"))?;
    let again = "cannot read its rights again";
    let now = file.metadata().map_err(said(again))?;
    if open_to_others(file, &now).map_err(said(again))? || now.mode() & STICKY != 0 {
        return Err((
            "it is still open to other accounts after its mode was set; this file system may \
             not keep modes",
            format!("mode {:o}", now.mode() & 0o7777),
        ));
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
pub mod acl {
    use std::{fs::File, io};

    pub fn allows(_: &File) -> io::Result<bool> {
        Ok(false)
    }

    pub fn clear(_: &File) -> io::Result<()> {
        Ok(())
    }
}

/// The extended access list of macOS (`<sys/acl.h>` of Apple's Libc), which
/// `libc` does not declare. A list counts if one of its entries allows
/// something; one that only denies (the system puts one on a user's own
/// folders) gives nobody a right.
#[cfg(target_os = "macos")]
pub mod acl {
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;

    const EXTENDED: c_int = 0x100; // ACL_TYPE_EXTENDED
    const FIRST: c_int = 0; // ACL_FIRST_ENTRY
    const NEXT: c_int = -1; // ACL_NEXT_ENTRY
    const ALLOW: c_int = 1; // ACL_EXTENDED_ALLOW

    #[allow(unsafe_code)]
    extern "C" {
        fn acl_get_fd_np(fd: c_int, kind: c_int) -> *mut c_void;
        fn acl_get_link_np(path: *const c_char, kind: c_int) -> *mut c_void;
        fn acl_set_fd_np(fd: c_int, acl: *mut c_void, kind: c_int) -> c_int;
        fn acl_init(count: c_int) -> *mut c_void;
        fn acl_free(object: *mut c_void) -> c_int;
        fn acl_get_entry(acl: *mut c_void, id: c_int, entry: *mut *mut c_void) -> c_int;
        fn acl_get_tag_type(entry: *mut c_void, tag: *mut c_int) -> c_int;
    }

    /// Whether the list `get` answered has an entry that allows; frees it.
    /// No list is answered as a null pointer with `ENOENT`.
    #[allow(unsafe_code)]
    fn any_allow(list: *mut c_void) -> io::Result<bool> {
        if list.is_null() {
            let e = io::Error::last_os_error();
            return match e.raw_os_error() {
                Some(libc::ENOENT | libc::ENOTSUP) => Ok(false),
                _ => Err(e),
            };
        }
        let (mut entry, mut id, mut found) = (std::ptr::null_mut(), FIRST, Ok(false));
        // SAFETY: `list` is a list the library gave, read until it has no
        // next entry and freed once.
        unsafe {
            while acl_get_entry(list, id, &mut entry) == 0 {
                id = NEXT;
                let mut tag = 0;
                if acl_get_tag_type(entry, &mut tag) != 0 {
                    found = Err(io::Error::last_os_error());
                    break;
                }
                if tag == ALLOW {
                    found = Ok(true);
                    break;
                }
            }
            acl_free(list);
        }
        found
    }

    #[allow(unsafe_code)]
    pub fn allows(file: &File) -> io::Result<bool> {
        // SAFETY: the descriptor is open for as long as `file` is borrowed.
        any_allow(unsafe { acl_get_fd_np(file.as_raw_fd(), EXTENDED) })
    }

    /// [`allows`] by name, no link followed: for a directory its owner cannot
    /// open, which is only looked at.
    #[allow(unsafe_code)]
    pub fn allows_at(path: &std::path::Path) -> io::Result<bool> {
        let path = CString::new(path.as_os_str().as_bytes())?;
        // SAFETY: the path ends in a zero byte and is only read.
        any_allow(unsafe { acl_get_link_np(path.as_ptr(), EXTENDED) })
    }

    /// Puts an empty list in the place of one that allows something.
    #[allow(unsafe_code)]
    pub fn clear(file: &File) -> io::Result<()> {
        if !allows(file)? {
            return Ok(());
        }
        // SAFETY: an empty list is made, set on an open descriptor and freed.
        unsafe {
            let none = acl_init(0);
            if none.is_null() {
                return Err(io::Error::last_os_error());
            }
            let set = acl_set_fd_np(file.as_raw_fd(), none, EXTENDED);
            let e = io::Error::last_os_error();
            acl_free(none);
            if set != 0 {
                return Err(e);
            }
        }
        Ok(())
    }
}
