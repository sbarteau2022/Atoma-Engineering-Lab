//! Provenance: written in this repository (2026-12-30, the independent review
//! of the ledger). The identity record is read without waiting on what stands
//! at its name. Alone in its file: it starts a process, and a process just
//! started holds for a moment the locks of the ones beside it.
#![cfg(feature = "edge")]

mod common;

use common::TempDir;
use om_memory::{open, IDENTITY_FILE};
use std::process::Command;
use std::time::Duration;

#[test]
fn a_pipe_or_a_device_at_the_identity_record_is_refused_at_once() {
    for (what, make) in [("pipe", "mkfifo"), ("zero", "ln")] {
        let temp = TempDir::new(what);
        let dir = temp.path().to_path_buf();
        drop(open(&dir).unwrap());
        let record = dir.join(IDENTITY_FILE);
        std::fs::remove_file(&record).unwrap();
        let mut command = Command::new(make);
        if make == "ln" {
            command.args(["-s", "/dev/zero"]);
        }
        assert!(command.arg(&record).status().unwrap().success());
        let (said, heard) = std::sync::mpsc::channel();
        std::thread::spawn(move || said.send(open(&dir).map(drop).unwrap_err().to_string()));
        let e = heard
            .recv_timeout(Duration::from_secs(20))
            .unwrap_or_else(|e| panic!("{what}: the open did not return ({e})"));
        // The link to the device is not followed, and is not "no record".
        assert!(e.contains("identity record cannot be read"), "{what}: {e}");
    }
}
