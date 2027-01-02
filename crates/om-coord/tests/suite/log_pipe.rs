//! A coordinator log is read from a folder other programs write to.
//!
//! Provenance: written in this repository (2027-01-02, crate audit).

use om_coord::CoordLog;
use om_harness::ir::harness::Digest32;

/// A pipe under the log's name is refused at once; a plain open would wait for
/// a writer that never comes.
#[test]
fn a_pipe_in_place_of_the_log_is_refused_and_not_waited_on() {
    let dir = std::env::temp_dir().join(format!("om-coord-pipe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let at = dir.join("coord.log");
    let made = std::process::Command::new("mkfifo").arg(&at).status();
    assert!(made.unwrap().success());
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(CoordLog::read_verified(&at, Digest32::ZERO).err()));
    let said = rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("the read waits on the pipe")
        .expect("a pipe was read as a log");
    assert!(said.to_string().contains("not a regular file"), "{said}");
    std::fs::remove_dir_all(dir).unwrap();
}
