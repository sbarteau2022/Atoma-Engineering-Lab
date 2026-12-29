//! What the record writers leave after a write that fails, and what the
//! readers do with a name that is no regular file.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND
//! 3.3.2, findings SRV-2, SRV-3, SRV-4 and SRV-8).

mod common;

use common::Dir;
use om_ir::digest::Digest32;
use om_server::edge_log::{read_edge_log, EdgeWriter, Gated, RecordId};
use om_server::engine::Asked;
use om_server::relay::{Fault, Mode, Record, RelayConfig, UpstreamUrl};
use std::path::{Path, PathBuf};
use std::time::Duration;

const CHILD: &str = "OM_SERVER_TEST_WRITE_DIR";

/// Runs the test `name` of this program again, in a process that can write no
/// file past `blocks` blocks of 512 bytes: a write beyond that fails part way,
/// as on a full disk.
#[cfg(target_os = "linux")]
fn under_a_file_limit(name: &str, blocks: u32, dir: &Path) {
    let script =
        format!("trap '' XFSZ; ulimit -S -f {blocks}; exec \"$0\" {name} --exact --nocapture");
    let out = std::process::Command::new("sh")
        .args(["-c", &script])
        .arg(std::env::current_exe().unwrap())
        .env(CHILD, dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("1 passed"));
}

fn lift_the_limit() {
    let st = std::process::Command::new("prlimit")
        .args(["--pid", &std::process::id().to_string()])
        .arg("--fsize=unlimited:unlimited")
        .status()
        .unwrap();
    assert!(st.success());
}

fn asked() -> Asked {
    Asked {
        body: Digest32::ZERO,
        gated: Gated::NoGate,
    }
}

#[cfg(target_os = "linux")]
#[test]
fn an_edge_frame_that_is_not_written_whole_is_cut_off() {
    let Some(dir) = std::env::var_os(CHILD).map(PathBuf::from) else {
        let dir = Dir::new("torn-edge");
        std::fs::create_dir_all(&dir.0).unwrap();
        under_a_file_limit(
            "an_edge_frame_that_is_not_written_whole_is_cut_off",
            2,
            &dir.0,
        );
        return;
    };
    let mut w = EdgeWriter::create(&dir, Digest32::ZERO).unwrap();
    let mut written = 0;
    while w
        .append(written + 1, written + 1, asked(), &[1, 2, 3])
        .is_ok()
    {
        written += 1;
    }
    let log = read_edge_log(&dir).unwrap();
    assert_eq!((log.frames.len() as u64, log.torn), (written, 0));
    lift_the_limit();
    let next = w.append(written + 1, written + 1, asked(), &[1]).unwrap();
    assert_eq!(next.seq, written + 1);
    let log = read_edge_log(&dir).unwrap();
    assert_eq!((log.frames.len() as u64, log.torn), (written + 1, 0));
}

#[cfg(target_os = "linux")]
#[test]
fn a_record_id_that_is_not_written_whole_leaves_no_file() {
    let Some(dir) = std::env::var_os(CHILD).map(PathBuf::from) else {
        let dir = Dir::new("torn-id");
        std::fs::create_dir_all(&dir.0).unwrap();
        under_a_file_limit(
            "a_record_id_that_is_not_written_whole_leaves_no_file",
            0,
            &dir.0,
        );
        assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 0);
        return;
    };
    let id = RecordId::draw(Digest32::ZERO, Digest32::ZERO).unwrap();
    assert!(id.write(&dir).is_err());
}

fn relay_config(run_dir: PathBuf) -> RelayConfig {
    RelayConfig {
        mode: Mode::Live {
            url: UpstreamUrl::parse("http://127.0.0.1:1/v1").unwrap(),
            bearer: None,
            timeout: Duration::from_secs(1),
        },
        model: "m".into(),
        context_window: 10,
        run_dir,
    }
}

#[test]
fn a_relay_exchange_whose_head_is_not_written_leaves_a_record_that_verifies() {
    let base = Dir::new("torn-relay");
    std::fs::create_dir_all(&base.0).unwrap();
    let dir = base.file("run");
    let mut r = Record::create(&dir, &relay_config(dir.clone())).unwrap();
    let ask = |r: &mut Record, body: &[u8]| r.exchange(b"{}", body, &Err(Fault::Timeout), None);
    assert_eq!(ask(&mut r, b"{\"a\":0}"), Ok(1));
    std::fs::create_dir(dir.join("relay.head.tmp")).unwrap();
    assert!(ask(&mut r, b"{\"a\":1}").is_err());
    std::fs::remove_dir(dir.join("relay.head.tmp")).unwrap();
    assert_eq!(ask(&mut r, b"{\"a\":2}"), Ok(2));
    let v = om_server::relay::verify(&dir).unwrap();
    assert_eq!(v.exchanges.len(), 2);
    assert_eq!(v.exchanges[1].forwarded, b"{\"a\":2}");
    assert_eq!(v.head, r.head());
}

/// Whether `read` answers at all, within a time a reader of a small file
/// never needs.
fn answers(read: impl FnOnce() -> bool + Send + 'static) -> Result<bool, ()> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(read()));
    rx.recv_timeout(Duration::from_secs(10)).map_err(|_| ())
}

#[test]
fn a_pipe_where_a_record_file_should_be_is_refused() {
    for name in ["edge.log", "record-id.bin", "relay.log"] {
        let dir = Dir::new("pipe");
        std::fs::create_dir_all(&dir.0).unwrap();
        let pipe = dir.file(name);
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        assert!(made.unwrap().success());
        let d = dir.0.clone();
        let read = match name {
            "edge.log" => answers(move || read_edge_log(&d).is_ok()),
            "record-id.bin" => answers(move || RecordId::read(&d).is_ok()),
            _ => answers(move || om_server::relay::verify(&d).is_ok()),
        };
        assert_eq!(read, Ok(false), "{name}");
    }
}
