//! What `read` does with something else than a log of this account's size
//! under the log's name.
//!
//! Provenance: written in this repository (2027-01-02, crate audit: TIM-1).

use om_times::{chain, read, Side, Writer, FILE_TIMES};
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("om-times-files-{}-{tag}", std::process::id()));
    fs::remove_dir_all(&d).ok();
    fs::create_dir_all(&d).unwrap();
    d
}

/// On a thread of its own: a read that waits for a pipe's writer fails the
/// test instead of holding it.
fn refusal(d: PathBuf) -> String {
    let (tell, told) = std::sync::mpsc::channel();
    std::thread::spawn(move || tell.send(read(&d).map(|_| ()).map_err(|e| e.to_string())));
    told.recv_timeout(Duration::from_secs(20))
        .expect("the read does not wait")
        .expect_err("the read is refused")
}

#[test]
fn a_pipe_and_a_link_are_not_read() {
    let d = dir("pipe");
    let made = std::process::Command::new("mkfifo")
        .arg(d.join(FILE_TIMES))
        .status();
    assert!(made.unwrap().success());
    assert!(refusal(d.clone()).contains("it is a pipe"));

    // Another folder's log, whole, behind a link.
    let other = dir("other");
    Writer::create(&other, Side::Server, om_ir::digest::Digest32([1; 32]))
        .unwrap()
        .close()
        .unwrap();
    let d = dir("link");
    std::os::unix::fs::symlink(other.join(FILE_TIMES), d.join(FILE_TIMES)).unwrap();
    assert!(refusal(d).contains("it is a link"));
}

#[test]
fn a_log_over_the_bound_is_not_read() {
    let d = dir("long");
    let file = fs::File::create(d.join(FILE_TIMES)).unwrap();
    // Sparse: no disk is used.
    file.set_len(chain::LARGEST_LOG + 1).unwrap();
    let why = refusal(d.clone());
    assert!(why.contains("longer than"), "{why}");
    fs::remove_dir_all(d).unwrap();
}
