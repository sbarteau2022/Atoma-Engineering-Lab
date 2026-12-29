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

/// Sets or lifts the immutable flag, which makes a file refuse both a write
/// and a cut. Only root may, and not on every filesystem.
#[cfg(target_os = "linux")]
fn immutable(path: &Path, on: bool) -> bool {
    let flag = if on { "+i" } else { "-i" };
    let done = std::process::Command::new("chattr")
        .arg(flag)
        .arg(path)
        .status();
    done.is_ok_and(|s| s.success())
}

/// Once the edge log can take no more, a request is not submitted, the health
/// answer says so, and no answer names the run's folder.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread")]
async fn a_server_whose_edge_log_takes_no_more_submits_nothing() {
    use common::{generate_body, post_json, prompt, start, Options};
    use hyper::{Method, Request, Version};
    let srv = start("edge-closed", Options::default()).await;
    let run = srv.run_dir.0.clone();
    let log = run.join("edge.log");
    let addr = srv.addr;
    let ask = || async move {
        let body = generate_body(&prompt(1, 5), 2, false);
        let a = post_json(Version::HTTP_11, addr, "/v1/generate", &body).await;
        (
            a.status.as_u16(),
            String::from_utf8_lossy(&a.body).into_owned(),
        )
    };
    let health = || async move {
        let get = Request::builder()
            .method(Method::GET)
            .uri(format!("http://{addr}/healthz"))
            .body(Default::default())
            .unwrap();
        common::send(Version::HTTP_11, get).await.status.as_u16()
    };
    assert_eq!(ask().await.0, 200);
    if !immutable(&log, true) {
        eprintln!("NOT CHECKED (needs root and a filesystem with the immutable flag)");
        return;
    }
    let mut said = Vec::new();
    for _ in 0..2 {
        said.push(ask().await);
    }
    let healthz = health().await;
    assert!(immutable(&log, false), "the flag must come off again");
    let (_, run_dir, _) = srv.shutdown().await;
    let inputs = std::fs::read(run_dir.file("inputs.log")).unwrap();
    let manifest = std::fs::read(run_dir.file("manifest.bin")).unwrap();
    let head = om_drive::run::RunManifest::decode(&manifest)
        .unwrap()
        .heads
        .input;
    let inputs = om_sched::InputLog::decode_verified(&inputs, head).unwrap();
    let submits = inputs
        .receipts()
        .iter()
        .filter(|r| matches!(r.body().event, om_sched::InputEvent::Submit(_)))
        .count();
    // The one served, and the one whose frame could not be written.
    assert_eq!(submits, 2);
    assert_eq!(healthz, 503);
    for (status, answer) in &said {
        assert_eq!(*status, 503, "{answer}");
        assert!(!answer.contains(run.to_str().unwrap()), "{answer}");
    }
}

/// Every file the offline commands and the reports read by name is refused
/// when it is a pipe, which would otherwise be waited on for ever.
#[test]
fn a_pipe_where_a_file_is_read_is_refused_by_the_commands() {
    let dir = Dir::new("pipes");
    let pipe = dir.file("pipe");
    let made = std::process::Command::new("mkfifo").arg(&pipe).status();
    assert!(made.unwrap().success());
    let p = pipe.to_str().unwrap();
    let out = dir.file("out");
    for args in [
        vec!["auth-verify", p, "--without-head"],
        vec!["recall-store", "--out", out.to_str().unwrap(), p],
    ] {
        let (code, _, err) = common::process::run_env(&args, &[]);
        assert!(
            code.is_some() && err.contains("not a regular file"),
            "{args:?}: {code:?} {err}"
        );
    }

    for name in ["atoms.txt", "manifest.bin"] {
        let made = std::process::Command::new("mkfifo")
            .arg(dir.file(name))
            .status();
        assert!(made.unwrap().success());
    }
    let d = dir.0.clone();
    let export = answers(move || om_server::atom_store::read_export(&d).is_ok());
    assert_eq!(export, Ok(false), "atoms.txt");
}

/// A file that does not start with the whole header of an edge log is
/// refused, whatever its length.
#[test]
fn an_edge_log_without_its_whole_header_is_refused() {
    use om_server::edge_log::{decode_edge_log, EDGE_HEADER_LEN};
    let mut whole = b"om-server-edge-log".to_vec();
    whole.extend(2u16.to_le_bytes());
    whole.resize(EDGE_HEADER_LEN, 7);
    decode_edge_log(&whole).unwrap();
    let mut other = whole.clone();
    other[0] ^= 1;
    for bytes in [&other[..], &whole[..20], &whole[..EDGE_HEADER_LEN - 1]] {
        let e = decode_edge_log(bytes).unwrap_err().to_string();
        assert!(e.contains("does not start with its header"), "{e}");
    }
}
