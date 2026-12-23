//! The write-ahead record: the attempt is on disk before the call, the file
//! is the log, and a cut chain is evidence.
//!
//! Provenance: written in this repository (first added in commit 39f8f03,
//! 2026-12-13, "Harness: capability gate at dispatch, tool packets, MCP stdio
//! executor").

use crate::common::*;
use om_harness::ir::harness::{Outcome, Plan, RefusalKind};
use om_harness::{replay, AuditFile, DirStore, PacketReport, ReceiptLog};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Offsets of the frames of a log file: a 16-byte header, then frames of
/// `u32 length`, the body and a 32-byte digest.
fn frame_ends(log: &[u8]) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut pos = 16;
    while pos < log.len() {
        let len = u32::from_le_bytes(log[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4 + len + 32;
        ends.push(pos);
    }
    assert_eq!(pos, log.len());
    ends
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn two_call_plan(f: &Fixture, calls: u32) -> Plan {
    plan_with(
        vec![
            f.packet("one", &[], "echo", r#"{"text":"1"}"#, vec![contains("1")]),
            f.packet("two", &[0], "echo", r#"{"text":"2"}"#, vec![contains("2")]),
        ],
        vec![f.grant("echo", calls, 10_000, 4096)],
    )
}

fn audited(f: &mut Fixture, plan: &Plan, dir: &Path) -> (om_harness::RunReport, PathBuf) {
    let path = dir.join("audit.log");
    let mut audit = AuditFile::create(&path).unwrap();
    let mut store = store(dir, "a");
    let report = f
        .engine()
        .run_audited(plan, &mut store, &mut audit)
        .unwrap();
    (report, path)
}

#[test]
fn the_audit_file_is_the_log_byte_for_byte_and_verifies_against_the_head() {
    let mut f = fixture("honest");
    let plan = two_call_plan(&f, 2);
    let work = TempDir::new("auditfile");
    let (report, path) = audited(&mut f, &plan, work.path());
    assert!(report.passed_all());
    let on_disk = std::fs::read(&path).unwrap();
    assert_eq!(on_disk, report.log().encode());
    let head = report.log().head();
    let read = ReceiptLog::read_verified(&path, head).unwrap();
    assert_eq!(read.attempts().len(), 2);
    assert_eq!(read.receipts().len(), 2);
    // attempt, receipt, attempt, receipt
    assert_eq!(frame_ends(&on_disk).len(), 4);
}

#[test]
fn the_attempt_is_on_disk_while_the_call_is_still_running() {
    let rig = Rig::new("durable");
    let path = rig.dir.path().join("audit.log");
    let thread_rig = rig.clone();
    let thread_path = path.clone();
    let handle = std::thread::spawn(move || {
        let transport = thread_rig.start("honest");
        let mut f = fixture_from(thread_rig.clone(), transport);
        let plan = plan_with(
            vec![f.packet(
                "slow",
                &[],
                "sleep",
                r#"{"ms":1500}"#,
                vec![contains("slept")],
            )],
            vec![f.grant("sleep", 1, 10_000, 4096)],
        );
        let mut audit = AuditFile::create(&thread_path).unwrap();
        let mut store = store(thread_rig.dir.path(), "a");
        let report = f
            .engine()
            .run_audited(&plan, &mut store, &mut audit)
            .unwrap();
        report.log().encode()
    });
    let started = Instant::now();
    let during = loop {
        let bytes = std::fs::read(&path).unwrap_or_default();
        if contains_bytes(&bytes, b"om-harness-attempt") {
            break bytes;
        }
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "no attempt record appeared"
        );
        std::thread::sleep(Duration::from_millis(5));
    };
    // The server has answered its handshake and not the call: the tool is
    // still sleeping, and the attempt record is already in the file.
    assert_eq!(rig.tee_lines().len(), 2);
    assert!(!contains_bytes(&during, b"om-harness-receipt"));
    assert_eq!(frame_ends(&during).len(), 1);
    let encoded = handle.join().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), encoded);
    assert!(encoded.starts_with(&during));
    assert_eq!(rig.tee_lines().len(), 3);
}

#[cfg(target_os = "linux")]
#[test]
fn an_attempt_that_cannot_be_written_stops_the_run_and_the_call_is_not_made() {
    let mut f = fixture("honest");
    let plan = two_call_plan(&f, 2);
    let full = std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/full")
        .unwrap();
    let mut audit = AuditFile::over(full);
    let work = TempDir::new("devfull");
    let mut store = store(work.path(), "a");
    let error = f
        .engine()
        .run_audited(&plan, &mut store, &mut audit)
        .expect_err("the run must stop");
    let text = error.to_string();
    assert!(text.contains("cannot write the audit file"), "{text}");
    // An honest echo answers within milliseconds; give a call that was made
    // ample time to show.
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(
        f.rig.tee_lines().len(),
        2,
        "the server was called although its attempt was not recorded"
    );
}

#[test]
fn a_chain_cut_after_an_attempt_is_an_interrupted_call_that_stays_spent() {
    // A run is killed after the attempt for the second call was written and
    // before its receipt. The file ends with the attempt.
    let mut f = fixture("honest");
    let plan = two_call_plan(&f, 2);
    let work = TempDir::new("cut");
    let (report, path) = audited(&mut f, &plan, work.path());
    let bytes = std::fs::read(&path).unwrap();
    let ends = frame_ends(&bytes);
    assert_eq!(ends.len(), 4);
    let cut = &bytes[..ends[2]];
    let head = report.log().attempts()[1].digest();
    let log = ReceiptLog::decode_verified(cut, head).unwrap();
    assert_eq!(log.attempts().len(), 2);
    assert_eq!(log.receipts().len(), 1);

    let store = DirStore::open(work.path().join("store-a")).unwrap();
    let replayed = replay(&plan, &log, &store);
    assert!(
        replayed.identical(),
        "{:?} {:?}",
        replayed.mismatches(),
        replayed.chain_mismatches()
    );
    assert_eq!(
        replayed.interrupted(),
        &[2],
        "the dangling attempt is chain entry 2"
    );

    // Resume with a new server: packet 0 is carried; packet 1 had an attempt
    // that no receipt follows. That call is spent, so with a grant of 2 the
    // retry is refused, not made a third time.
    let mut g = f.respawn("honest");
    let mut store = DirStore::open(work.path().join("store-a")).unwrap();
    let again = g.engine().resume(&plan, &log, &mut store).unwrap();
    assert!(
        matches!(again.packets()[0], PacketReport::Carried { .. }),
        "{:?}",
        again.packets()
    );
    let PacketReport::Escalated { receipt, .. } = &again.packets()[1] else {
        panic!("{:?}", again.packets()[1]);
    };
    let body = again.log().receipts()[*receipt].body();
    assert_eq!(body.refusal, Some(RefusalKind::GrantExhausted));
    assert_eq!(body.outcome, Outcome::Escalate);
    assert!(!again.passed_all());
}

#[test]
fn a_resumed_audit_file_continues_the_prior_one() {
    let mut f = fixture("honest");
    let plan = two_call_plan(&f, 4);
    let work = TempDir::new("resumed");
    let (report, path) = audited(&mut f, &plan, work.path());
    // Resume from the first receipt only: cut after attempt 1 and receipt 1.
    let bytes = std::fs::read(&path).unwrap();
    let ends = frame_ends(&bytes);
    let head = report.log().receipts()[0].digest();
    let prior = ReceiptLog::decode_verified(&bytes[..ends[1]], head).unwrap();

    let mut g = f.respawn("honest");
    let second = work.path().join("audit-2.log");
    let mut audit = AuditFile::create_continuing(&second, &prior).unwrap();
    let mut store = DirStore::open(work.path().join("store-a")).unwrap();
    let resumed = g
        .engine()
        .resume_audited(&plan, &prior, &mut store, &mut audit)
        .unwrap();
    assert!(resumed.passed_all(), "{:?}", resumed.packets());
    assert_eq!(std::fs::read(&second).unwrap(), resumed.log().encode());
    assert!(resumed.log().encode().starts_with(&bytes[..ends[1]]));
}
