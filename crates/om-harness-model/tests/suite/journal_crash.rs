//! Packet LOOP-WAL: a run whose process dies mid-run leaves its chain, and
//! `om-loop recover` closes the record.
//!
//! Provenance: written in this repository (2026-12-25). `om-loop` runs as
//! the program it is against the protocol peer; the process is killed for
//! real (SIGKILL) by the shell call it is making, and every cut of a
//! finished journal is recovered.

use super::common::*;
use om_harness::ir::harness_loop::EntryKind;
use om_harness::LoopLog;
use om_harness_model::journal::{recover_bytes, stopped};
use std::process::Command;

fn task(dir: &TempDir) -> std::path::PathBuf {
    let path = dir.path().join("task.txt");
    std::fs::write(&path, b"Make two files.").unwrap();
    path
}

const ARGS: [&str; 5] = [
    "--context-window",
    "8192",
    "--tokens-unlimited",
    "--unjailed-shell",
    "--no-lane",
];

fn recover(out: &std::path::Path) -> std::process::Output {
    Command::new(recorder_path())
        .arg("recover")
        .arg(out)
        .output()
        .unwrap()
}

#[test]
fn a_finished_run_leaves_no_journal_and_its_loop_log_is_the_journal() {
    let peer = Peer::start(&[
        "call\tc1\tshell\t{\"script\":\"echo a > a.txt\"}",
        "finish-call",
    ]);
    let dir = TempDir::new("journal-finished");
    let out = dir.path().join("run");
    ok(&record(&peer, &out, &task(&dir), &ARGS));
    assert!(!out.join("loop.journal").exists());
    let head = hex(std::fs::read_to_string(out.join("loop.head"))
        .unwrap()
        .trim());
    LoopLog::read_verified(&out.join("loop.log"), head).unwrap();
    // A finished run is not recovered.
    let r = recover(&out);
    assert_eq!(r.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&r.stderr).contains("holds run.txt"),
        "{}",
        String::from_utf8_lossy(&r.stderr)
    );
}

/// The shell call kills the om-loop process it runs under (walking up from
/// its parent to the process named om-loop), as a crash or an OOM kill
/// would: no destructor, no flush.
#[cfg(target_os = "linux")]
#[test]
fn a_run_killed_during_a_call_is_recovered_with_that_call_in_flight() {
    let kill = "p=$PPID; while [ \\\"$(cat /proc/$p/comm)\\\" != om-loop ]; do p=$(cut -d' ' -f4 /proc/$p/stat); done; echo b > b.txt; kill -KILL $p; sleep 5";
    let peer = Peer::start(&[
        "call\tc1\tshell\t{\"script\":\"echo a > a.txt\"}",
        &format!("call\tc2\tshell\t{{\"script\":\"{kill}\"}}"),
        "finish-call",
    ]);
    let dir = TempDir::new("journal-killed");
    let out = dir.path().join("run");
    let result = record(&peer, &out, &task(&dir), &ARGS);
    use std::os::unix::process::ExitStatusExt;
    assert_eq!(
        result.status.signal(),
        Some(9),
        "stderr={}",
        String::from_utf8_lossy(&result.stderr)
    );
    // The process died: no run.txt, no loop.log; the journal is there.
    assert!(!out.join("run.txt").exists());
    assert!(!out.join("loop.log").exists());
    let journal = std::fs::read(out.join("loop.journal")).unwrap();
    // The second call's effect is on disk; the run never saw its result.
    assert!(out.join("work").join("b.txt").exists());

    // A journal whose lock is held is a live run's: refused, nothing read.
    let held = std::fs::File::open(out.join("loop.journal")).unwrap();
    held.try_lock().unwrap();
    let live = recover(&out);
    assert_eq!(live.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&live.stderr).contains("held by a live run"),
        "{}",
        String::from_utf8_lossy(&live.stderr)
    );
    assert!(!out.join("run.txt").exists());
    drop(held);

    let r = recover(&out);
    let text = ok_stdout(&r);
    assert!(
        text.starts_with("outcome: none (the process died"),
        "{text}"
    );
    assert!(text.contains("\nturns_with_a_receipt: 1\n"), "{text}");
    assert!(text.contains("\nlast_entry: Intent\n"), "{text}");
    assert!(
        text.contains("\ncalls_in_flight: 1 started in turn 2"),
        "{text}"
    );
    assert!(text.contains("\ncall_started: seq="), "{text}");
    assert_eq!(std::fs::read_to_string(out.join("run.txt")).unwrap(), text);
    // Packet AGG-1: the recovered run's report is compiled beside it.
    let report = dir.path().join("run.report");
    assert!(
        report.join("index.html").is_file(),
        "{}",
        String::from_utf8_lossy(&r.stderr)
    );
    // A killed run wrote no transcript, so its timed requests were not
    // compared with one, and its log says so rather than passing quietly.
    let agent = std::fs::read_to_string(report.join("agents/loop.json")).unwrap();
    assert!(
        agent.contains(
            "\"requests_checked\": {\"absent\": \"the run did not close and wrote no transcript"
        ),
        "{agent}"
    );
    // The partial log is the journal's whole frames, byte for byte, and
    // verifies against the head written beside it.
    let partial = std::fs::read(out.join("loop.partial.log")).unwrap();
    assert_eq!(&journal[..partial.len()], &partial[..]);
    let head = hex(std::fs::read_to_string(out.join("loop.partial.head"))
        .unwrap()
        .trim());
    let log = LoopLog::read_verified(&out.join("loop.partial.log"), head).unwrap();
    assert!(log.closed().is_none());
    assert!(matches!(
        log.entries().last().unwrap().body().kind,
        EntryKind::Intent {
            turn: 2,
            call: 0,
            ..
        }
    ));
    // A recovered run has no closed record: it is not opened at a turn,
    // and the refusal names why (step and --from both open it so).
    let step = Command::new(recorder_path())
        .args(["step"])
        .arg(&out)
        .arg("1")
        .output()
        .unwrap();
    assert!(!step.status.success());
    let why = String::from_utf8_lossy(&step.stderr);
    assert!(
        why.contains(
            "was recovered after its process died (om-loop recover) and has no closed record"
        ),
        "{why}"
    );
    // The journal itself is left as it was found, and a second recover is
    // refused: the folder now holds run.txt.
    assert_eq!(std::fs::read(out.join("loop.journal")).unwrap(), journal);
    assert_eq!(recover(&out).status.code(), Some(1));
}

/// Every cut of a finished journal, as a process that died at that byte
/// would leave it: the whole frames before the cut are recovered, and
/// nothing after them.
#[test]
fn every_cut_of_a_journal_recovers_the_frames_before_it() {
    let peer = Peer::start(&[
        "call\tc1\tshell\t{\"script\":\"echo a > a.txt\"}",
        "call\tc2\tshell\t{\"script\":\"echo b > b.txt\"}",
        "finish-call",
    ]);
    let dir = TempDir::new("journal-cuts");
    let out = dir.path().join("run");
    ok(&record(&peer, &out, &task(&dir), &ARGS));
    let bytes = std::fs::read(out.join("loop.log")).unwrap();
    let head = hex(std::fs::read_to_string(out.join("loop.head"))
        .unwrap()
        .trim());
    let full = LoopLog::decode_verified(&bytes, head).unwrap();
    // The end of each frame.
    let header = om_harness::agent::header_bytes().len();
    let mut ends = vec![header];
    for r in full.entries() {
        ends.push(ends.last().unwrap() + r.frame().len());
    }
    assert_eq!(*ends.last().unwrap(), bytes.len());
    for cut in 0..=bytes.len() {
        let got = recover_bytes(&bytes[..cut]);
        if cut < header {
            assert!(got.is_err(), "cut={cut}");
            continue;
        }
        let r = got.unwrap_or_else(|e| panic!("cut={cut}: {e}"));
        let whole = ends.iter().rposition(|&e| e <= cut).unwrap();
        assert_eq!(r.log.len(), whole, "cut={cut}");
        assert_eq!(r.whole_len, ends[whole], "cut={cut}");
        assert_eq!(r.torn_bytes, cut - ends[whole], "cut={cut}");
        assert_eq!(r.log.entries(), &full.entries()[..whole], "cut={cut}");
        // Calls in flight: the intents after the last turn receipt.
        let s = stopped(&r.log);
        let after = r
            .log
            .entries()
            .iter()
            .rev()
            .take_while(|e| !matches!(e.body().kind, EntryKind::Turn(_)))
            .filter(|e| matches!(e.body().kind, EntryKind::Intent { .. }))
            .count();
        assert_eq!(s.started.len(), after, "cut={cut}");
    }
    // A journal that holds the Close of a run whose files were never written
    // is recovered as it is: the Close is kept, not minted again, and said.
    let r = recover_bytes(&bytes).unwrap();
    let s = stopped(&r.log);
    assert_eq!(s.last_kind, "Close");
    let text = om_harness_model::journal::recovered_lines(&r, &s);
    assert!(text.contains("the run's Close entry is on disk"), "{text}");
    // A whole frame that was changed is refused, not forgiven as torn.
    let mut bad = bytes.clone();
    bad[ends[2] + 10] ^= 1;
    let e = recover_bytes(&bad).unwrap_err().to_string();
    assert!(e.contains("damaged, not cut short"), "{e}");
    // A changed length with whole frames after it is damage, not a torn
    // end, and nothing is kept past it as if it were (the coordinator
    // journal's rule, om-coord finding COO-1).
    let mut bad = bytes.clone();
    bad[ends[1]..ends[1] + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    let e = recover_bytes(&bad).unwrap_err().to_string();
    assert!(e.contains("damaged, not cut short"), "{e}");
    // What one interrupted append leaves is forgiven: the last frame's
    // digest wrong, or zeros where it would be.
    let last = ends[ends.len() - 2];
    let mut torn = bytes.clone();
    *torn.last_mut().unwrap() ^= 1;
    let r = recover_bytes(&torn).unwrap();
    assert_eq!((r.whole_len, r.torn_bytes), (last, bytes.len() - last));
    let mut zeros = bytes.clone();
    zeros[last..].fill(0);
    let r = recover_bytes(&zeros).unwrap();
    assert_eq!((r.whole_len, r.torn_bytes), (last, bytes.len() - last));
}

/// What one synced append costs on this machine, printed (not asserted):
/// the entries of a finished run appended again, each with its sync.
#[test]
fn the_cost_of_a_synced_append_is_printed() {
    use om_harness::JournalPort;
    use om_harness_model::journal::FileJournal;
    let peer = Peer::start(&[
        "call\tc1\tshell\t{\"script\":\"echo a > a.txt\"}",
        "finish-call",
    ]);
    let dir = TempDir::new("journal-cost");
    let out = dir.path().join("run");
    ok(&record(&peer, &out, &task(&dir), &ARGS));
    let bytes = std::fs::read(out.join("loop.log")).unwrap();
    let head = hex(std::fs::read_to_string(out.join("loop.head"))
        .unwrap()
        .trim());
    let log = LoopLog::decode_verified(&bytes, head).unwrap();
    let mut times = Vec::new();
    for round in 0..20 {
        let mut j = FileJournal::create(&dir.path().join(format!("j{round}"))).unwrap();
        for r in log.entries() {
            let t = std::time::Instant::now();
            j.append(r).unwrap();
            times.push(t.elapsed().as_micros());
        }
        assert_eq!(
            j.finish(&log, &dir.path().join(format!("j{round}")))
                .unwrap(),
            head
        );
    }
    times.sort_unstable();
    let at = |q: usize| times[(times.len() - 1) * q / 100];
    println!(
        "journal append+fdatasync: n={} p50={}us p90={}us max={}us",
        times.len(),
        at(50),
        at(90),
        times[times.len() - 1]
    );
}
