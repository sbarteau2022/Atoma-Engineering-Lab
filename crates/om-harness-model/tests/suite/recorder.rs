//! The harness command `om-loop`, run as the program it is, against the protocol peer
//! (a conformance fixture, not a model). The checks are on what it writes.
//!
//! Provenance: written in this repository (first added in commit d0638ea,
//! 2026-12-13, "Add the model edge: an HTTP/1.1 port, a protocol peer and a
//! recorder").

use super::common::*;
use om_harness::ir::harness_loop::{LoopOutcome, LoopPlan, ToolTarget};
use om_harness::{replay_loop, DirStore, LoopLog};
use om_ir::digest::Digest32;
use std::path::Path;

fn task_file(dir: &TempDir) -> std::path::PathBuf {
    let path = dir.path().join("task.txt");
    std::fs::write(&path, b"List the files in the directory.").unwrap();
    path
}

fn hex(text: &str) -> Digest32 {
    assert_eq!(text.len(), 64, "{text}");
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
    }
    Digest32(out)
}

/// Packet HARDEN-1: the run's folder holds its prompts, replies and tool
/// output, so the recorder closes it to every other account, whether it made
/// the folder or was given an empty one that others could enter.
#[test]
fn the_run_folder_is_closed_to_other_accounts() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new("recorder-private");
    let made = dir.path().join("made");
    // One that everybody could enter, and one that only the group could.
    let (found, group) = (dir.path().join("found"), dir.path().join("group"));
    for (open, mode) in [(&found, 0o755), (&group, 0o750)] {
        std::fs::create_dir_all(open).unwrap();
        std::fs::set_permissions(open, std::fs::Permissions::from_mode(mode)).unwrap();
    }
    for out in [&made, &found, &group] {
        let peer = Peer::start(&["finish-call"]);
        let result = record(
            &peer,
            out,
            &task_file(&dir),
            &["--context-window", "8192", "--token-ceiling", "100000"],
        );
        ok(&result);
        let mode = std::fs::metadata(out).unwrap().permissions().mode() & 0o7777;
        assert_eq!(mode, 0o700, "{}", out.display());
        // The run inside it is whole: the folder is closed, not the run.
        assert!(out.join("loop.head").is_file());
    }
}

#[test]
fn a_recorded_run_writes_the_transcript_the_log_and_the_store_and_they_agree() {
    let peer = Peer::start(&[
        "call\tc1\tshell\t{\"script\":\"echo recorded > made.txt; echo done\"}",
        "finish-call",
    ]);
    let dir = TempDir::new("recorder");
    let out = dir.path().join("run");
    let result = record(
        &peer,
        &out,
        &task_file(&dir),
        &["--context-window", "8192", "--token-ceiling", "100000"],
    );
    assert!(
        result.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    // run.txt names the outcome and the replay check.
    let run_txt = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(run_txt.contains("outcome: Finished"), "{run_txt}");
    assert!(run_txt.contains("turns: 2"), "{run_txt}");
    assert!(run_txt.contains("tool_calls: 1"), "{run_txt}");
    assert!(run_txt.contains("http_exchanges: 2"), "{run_txt}");
    assert!(run_txt.contains("replay: the same chain"), "{run_txt}");
    assert!(run_txt.contains("faults: 0\n"), "{run_txt}");

    // The shell really ran, in the work directory the recorder made.
    assert_eq!(
        std::fs::read_to_string(out.join("work").join("made.txt")).unwrap(),
        "recorded\n"
    );

    // The transcript is the exact bytes of the exchanges, and each file's
    // sha256 is in transcript.sha256.
    let sums = std::fs::read_to_string(out.join("transcript.sha256")).unwrap();
    let mut listed = 0;
    for line in sums.lines() {
        let (digest, name) = line.split_once("  ").unwrap();
        let bytes = std::fs::read(out.join("transcript").join(name)).unwrap();
        assert_eq!(sha(&bytes), hex(digest), "{name}");
        listed += 1;
    }
    assert_eq!(listed, 6, "three files for each of two exchanges");
    assert_eq!(
        std::fs::read(out.join("transcript").join("001-request.json")).unwrap(),
        peer.request_body(1)
    );
    assert_eq!(
        std::fs::read(out.join("transcript").join("002-request.json")).unwrap(),
        peer.request_body(2)
    );
    let meta = std::fs::read_to_string(out.join("transcript").join("001-response.meta")).unwrap();
    assert!(meta.contains("status=200"), "{meta}");

    // The log verifies against the head the recorder wrote, and replays from
    // the plan and store it left.
    let head = hex(std::fs::read_to_string(out.join("loop.head"))
        .unwrap()
        .trim());
    let log = LoopLog::read_verified(&out.join("loop.log"), head).unwrap();
    assert_eq!(log.closed(), Some(LoopOutcome::Finished));
    let plan = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
    let mut store = DirStore::open(out.join("store")).unwrap();
    let again = replay_loop(&plan, &log, &mut store).unwrap();
    assert_eq!(again.log.head(), head);

    // A log read against any other head is refused.
    assert!(LoopLog::read_verified(&out.join("loop.log"), Digest32([9; 32])).is_err());
}

#[test]
fn a_run_that_stops_for_a_reason_is_a_recorded_result_not_a_failure_of_the_recorder() {
    let peer = Peer::start(&["http\t401"]);
    let dir = TempDir::new("recorder-auth");
    let out = dir.path().join("run");
    let result = record(
        &peer,
        &out,
        &task_file(&dir),
        &["--context-window", "8192", "--tokens-unlimited"],
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let run_txt = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(run_txt.contains("outcome: ModelFailed(Auth)"), "{run_txt}");
    assert!(run_txt.contains("replay: the same chain"), "{run_txt}");
    // The endpoint's own words for the failure are in run.txt, with the turn
    // and the try; the log holds the kind only.
    assert!(run_txt.contains("faults: 1\n"), "{run_txt}");
    assert!(
        run_txt.contains("fault: turn=1 site=ModelCall { attempt: 1 } text="),
        "{run_txt}"
    );
    assert!(run_txt.contains("401"), "{run_txt}");
}

#[test]
fn a_run_that_ends_in_an_error_leaves_its_transcript_its_faults_and_its_partial_log() {
    // The loop's error path, reached for real: the protocol peer's second
    // fixture has the shell tool replace the run's own store directory with a
    // file, so the real store fails the next write. Before that, one model
    // call fails with a 503 and is retried.
    let peer = Peer::start(&[
        "http\t503",
        "call\tc1\tshell\t{\"script\":\"rm -rf ../store && : > ../store\"}",
        "finish-call",
    ]);
    let dir = TempDir::new("recorder-abort");
    let out = dir.path().join("run");
    let task = task_file(&dir);
    // Unjailed: a jailed shell cannot reach the run's store (finding F-C1;
    // tests/suite/shell_jail.rs), and this test needs it to.
    let args = [
        "--context-window",
        "8192",
        "--tokens-unlimited",
        "--unjailed-shell",
    ];
    let result = record(&peer, &out, &task, &args);
    let stderr = String::from_utf8_lossy(&result.stderr).to_string();
    assert_eq!(result.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("the loop could not finish: harness.store:"),
        "{stderr}"
    );

    // The exchanges that happened are on disk with their checksums.
    let sums = std::fs::read_to_string(out.join("transcript.sha256")).unwrap();
    assert_eq!(sums.lines().count(), 6, "{sums}");
    for line in sums.lines() {
        let (digest, name) = line.split_once("  ").unwrap();
        let bytes = std::fs::read(out.join("transcript").join(name)).unwrap();
        assert_eq!(sha(&bytes), hex(digest), "{name}");
    }
    assert_eq!(
        std::fs::read(out.join("transcript").join("002-request.json")).unwrap(),
        peer.request_body(2)
    );

    // run.txt says there is no outcome, why, and what failed before it.
    let run_txt = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(run_txt.starts_with("outcome: none "), "{run_txt}");
    assert!(run_txt.contains("\nerror: harness.store:"), "{run_txt}");
    assert!(run_txt.contains("\nhttp_exchanges: 2\n"), "{run_txt}");
    assert!(run_txt.contains("\nfaults: 1\n"), "{run_txt}");
    assert!(
        run_txt.contains("fault: turn=1 site=ModelCall { attempt: 1 } text=")
            && run_txt.contains("503"),
        "{run_txt}"
    );

    // The entries minted before the error are kept as an unfinished chain.
    assert!(!out.join("loop.log").exists() && !out.join("loop.head").exists());
    let head = hex(std::fs::read_to_string(out.join("loop.partial.head"))
        .unwrap()
        .trim());
    let partial = LoopLog::read_verified(&out.join("loop.partial.log"), head).unwrap();
    assert_eq!(partial.closed(), None);
    assert!(run_txt.contains(&format!("entries_minted: {}\n", partial.len())));

    // The directory is not written over by a second attempt.
    let again = record(&peer, &out, &task, &args);
    assert_eq!(again.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&again.stderr).contains("already holds"));
    assert_eq!(
        std::fs::read_to_string(out.join("run.txt")).unwrap(),
        run_txt
    );
}

#[test]
fn the_recorder_refuses_what_it_was_not_told_and_what_it_would_overwrite() {
    let peer = Peer::start(&["finish-call", "finish-call", "finish-call"]);
    let dir = TempDir::new("recorder-refuse");
    let task = task_file(&dir);
    let out = dir.path().join("run");

    // No token ceiling stated: usage error, nothing written, no request.
    let r = record(&peer, &out, &task, &["--context-window", "8192"]);
    assert_eq!(r.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r.stderr).contains("token ceiling"));
    assert!(!out.exists());

    // An option it does not know.
    let r = record(&peer, &out, &task, &["--frobnicate"]);
    assert_eq!(r.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r.stderr).contains("unknown option"));

    // No context window and none reported by the endpoint: it will not open.
    let r = record(&peer, &out, &task, &["--tokens-unlimited"]);
    assert_eq!(
        r.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&r.stderr)
    );

    // A directory that already holds a run is not written over.
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("loop.log"), b"earlier").unwrap();
    let r = record(
        &peer,
        &out,
        &task,
        &["--context-window", "8192", "--tokens-unlimited"],
    );
    assert_eq!(r.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&r.stderr).contains("already holds"));
    assert_eq!(std::fs::read(out.join("loop.log")).unwrap(), b"earlier");

    // Nor is one that holds only a transcript, which an attempt that could
    // not finish leaves behind.
    let leftover = dir.path().join("leftover");
    std::fs::create_dir_all(leftover.join("transcript")).unwrap();
    std::fs::write(leftover.join("transcript").join("009-request.json"), b"old").unwrap();
    let r = record(
        &peer,
        &leftover,
        &task,
        &["--context-window", "8192", "--tokens-unlimited"],
    );
    assert_eq!(r.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&r.stderr).contains("already holds transcript files"),
        "{}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert!(!leftover.join("plan.bin").exists());

    // A task file that is not text.
    let bad = dir.path().join("bad.txt");
    std::fs::write(&bad, [0xff, 0xfe]).unwrap();
    let fresh = dir.path().join("fresh");
    let r = record(
        &peer,
        &fresh,
        &bad,
        &["--context-window", "8192", "--tokens-unlimited"],
    );
    assert_eq!(r.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&r.stderr).contains("not UTF-8"));
}

#[test]
fn unless_told_otherwise_it_asks_what_our_server_serves() {
    // Temperature 0, and a reply no longer than a quarter of the window, at
    // most 2048. A stated value wins.
    for (extra, temperature, max_tokens) in [
        (&["--context-window", "1280"][..], 0.0, 320),
        (&["--context-window", "262144"][..], 0.0, 2048),
        (
            &[
                "--context-window",
                "1280",
                "--max-output-tokens",
                "64",
                "--temperature-milli",
                "700",
            ][..],
            0.7,
            64,
        ),
    ] {
        let peer = Peer::start(&["finish-call"]);
        let dir = TempDir::new("recorder-defaults");
        let out = dir.path().join("run");
        let mut args = vec!["--tokens-unlimited"];
        args.extend(extra);
        let r = record(&peer, &out, &task_file(&dir), &args);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let body: serde_json::Value = serde_json::from_slice(&peer.request_body(1)).unwrap();
        assert_eq!(body["temperature"].as_f64(), Some(temperature), "{extra:?}");
        assert_eq!(body["max_tokens"], max_tokens, "{extra:?}");
        let run_txt = std::fs::read_to_string(out.join("run.txt")).unwrap();
        assert!(
            run_txt.contains("\nfrontier: this run opens no goal\n"),
            "{run_txt}"
        );
    }
}

#[test]
fn a_run_that_repeats_a_call_and_never_finishes_may_open_a_frontier_goal() {
    // The same call every turn until the turn limit: the loop warns of the
    // repeat and closes without a finish, so run.txt says a goal may open.
    let same = "call\tc1\tshell\t{\"script\":\"echo same\"}";
    let peer = Peer::start(&[same, same, same, same, same, same]);
    let dir = TempDir::new("recorder-frontier");
    let out = dir.path().join("run");
    let r = record(
        &peer,
        &out,
        &task_file(&dir),
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--max-turns",
            "5",
        ],
    );
    let run_txt = std::fs::read_to_string(out.join("run.txt"))
        .unwrap_or_else(|e| panic!("{e}: stderr={}", String::from_utf8_lossy(&r.stderr)));
    assert!(!run_txt.contains("outcome: Finished"), "{run_txt}");
    assert!(
        run_txt.contains(
            "\nfrontier: may open a goal (calls were repeated and the run ended without a finish)\n"
        ),
        "{run_txt}"
    );
}

/// `--shell-seconds` (2026-12-21, for agent sessions that build and test in a
/// clone): the shell tool's per-call wall is the stated number of seconds, 30
/// when the option is absent (the plan bytes of before), and a value outside
/// 1..=3600 is refused before anything is written.
#[test]
fn shell_seconds_sets_the_shell_tools_wall_and_refuses_values_outside_its_range() {
    fn shell_wall(out: &Path) -> u64 {
        let plan = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
        plan.parts()
            .tools
            .iter()
            .find_map(|t| match &t.target {
                ToolTarget::Process(p) if t.offer.name == b"shell" => Some(p.wall_millis),
                _ => None,
            })
            .expect("the plan declares shell")
    }
    let base = ["--context-window", "8192", "--token-ceiling", "100000"];
    let dir = TempDir::new("recorder-shell-seconds");
    let task = task_file(&dir);

    let peer = Peer::start(&["finish-call"]);
    let plain = dir.path().join("plain");
    let result = record(&peer, &plain, &task, &base);
    assert!(result.status.success());
    assert_eq!(shell_wall(&plain), 30_000);

    let peer = Peer::start(&["finish-call"]);
    let long = dir.path().join("long");
    let mut args = base.to_vec();
    args.extend(["--shell-seconds", "240"]);
    let result = record(&peer, &long, &task, &args);
    assert!(result.status.success());
    assert_eq!(shell_wall(&long), 240_000);

    // The run's own wall still bounds one call.
    let peer = Peer::start(&["finish-call"]);
    let capped = dir.path().join("capped");
    let mut args = base.to_vec();
    args.extend(["--shell-seconds", "240", "--wall-seconds", "100"]);
    let result = record(&peer, &capped, &task, &args);
    assert!(result.status.success());
    assert_eq!(shell_wall(&capped), 100_000);

    for bad in ["0", "3601"] {
        let peer = Peer::start(&["finish-call"]);
        let refused = dir.path().join(format!("refused-{bad}"));
        let mut args = base.to_vec();
        args.extend(["--shell-seconds", bad]);
        let result = record(&peer, &refused, &task, &args);
        assert!(!result.status.success(), "--shell-seconds {bad}");
        let err = String::from_utf8_lossy(&result.stderr);
        assert!(err.contains("outside 1..=3600"), "{err}");
        assert!(!refused.join("plan.bin").exists());
    }
}

/// A check that fails and is piped into `tail`: the model is told its status
/// (the second request holds it), the plan declares a shell enrolment reads
/// as one that reports pipes, and `--pre-pipefail-shell` gives the shell of
/// before, which says 0.
#[test]
fn a_failed_check_behind_a_pipe_is_shown_as_failed() {
    for (flags, shown, pipefail) in [
        (&[][..], "exit_code=101\\nno", true),
        (&["--pre-pipefail-shell"][..], "exit_code=0\\nno", false),
    ] {
        let peer = Peer::start(&[
            "call\tc1\tshell\t{\"script\":\"(echo no; exit 101) | tail -1\"}",
            "finish-call",
        ]);
        let dir = TempDir::new("recorder-pipe");
        let out = dir.path().join("run");
        let mut args = vec!["--context-window", "8192", "--token-ceiling", "100000"];
        args.extend_from_slice(flags);
        let result = record(&peer, &out, &task_file(&dir), &args);
        assert!(
            result.status.success(),
            "stderr={}",
            String::from_utf8_lossy(&result.stderr)
        );
        let asked = String::from_utf8(peer.request_body(2)).unwrap();
        assert!(asked.contains(shown), "{flags:?}: {asked}");
        let plan = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
        let ToolTarget::Process(tool) = &plan.tool(b"shell").unwrap().1.target else {
            panic!("the shell is not a process tool");
        };
        assert_eq!(om_harness_model::shell::has_pipefail(tool), pipefail);
    }
}
