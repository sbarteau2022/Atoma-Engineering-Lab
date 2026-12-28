//! What the process itself holds: its user, the switch that hides its memory
//! from its user's other processes, and random bytes.
//!
//! Provenance: written in this repository (2026-12-24, packet HARDEN-1). No
//! source file is carried.

/// 32 bytes of the operating system's random source (`getentropy`: no file
/// is opened, so none can be put in its place). Where the system gives none
/// it is an error, and nothing is made up.
#[allow(unsafe_code)]
pub fn random_32() -> Result<[u8; 32], String> {
    let mut drawn = [0u8; 32];
    // SAFETY: getentropy writes at most the given length, here the buffer's.
    if unsafe { libc::getentropy(drawn.as_mut_ptr().cast(), drawn.len()) } != 0 {
        return Err(format!(
            "cannot draw 32 bytes from the system (getentropy: {}); none are invented",
            std::io::Error::last_os_error()
        ));
    }
    Ok(drawn)
}

/// Makes this process's memory and environment unreadable to other processes
/// of the same user, through `/proc` and `ptrace` alike (`PR_SET_DUMPABLE`
/// 0), and says so if the system refuses. A process that holds a credential
/// calls this first. Not a boundary against root; it ends at `exec`. The
/// answer is whether the process is hidden now: without the switch (every
/// system but Linux) it is `false`, so that no record says a token is out of
/// reach when it is not.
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

/// The user this process acts as.
pub fn user() -> Option<u32> {
    Some(crate::rights::euid())
}
