//! Keeping a file's bytes out of the OS page cache (stage OFF, ONE_MIND.md
//! §3.4.5.6, PR-OFF-1). It lives here because it is a foreign call and this
//! crate is where the workspace's unsafe code is allowed; `om-drive` forbids
//! unsafe code.
//!
//! Provenance: written in this repository for stage OFF, 2026-12-22.

use std::fs::File;
use std::io;

/// Turns the page cache off for `f`, so its reads come from the device and
/// its writes are not kept in memory. On macOS this is
/// `fcntl(fd, F_NOCACHE, 1)`, which needs no privilege. On other systems it
/// does nothing and returns `Ok`: a read there may be served from the cache.
#[cfg(target_os = "macos")]
pub fn uncached(f: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    // <sys/fcntl.h>: #define F_NOCACHE 48
    const F_NOCACHE: i32 = 48;
    // SAFETY: the descriptor is open for as long as `f` is borrowed, and
    // F_NOCACHE takes one int argument and touches no memory of ours.
    if unsafe { fcntl(f.as_raw_fd(), F_NOCACHE, 1i32) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// See the macOS version: nothing to do here.
#[cfg(not(target_os = "macos"))]
pub fn uncached(_f: &File) -> io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_file_takes_the_setting() {
        let p = std::env::temp_dir().join(format!("om-uncached-{}", std::process::id()));
        let f = std::fs::File::create(&p).unwrap();
        super::uncached(&f).unwrap();
        drop(f);
        let _ = std::fs::remove_file(&p);
    }
}
