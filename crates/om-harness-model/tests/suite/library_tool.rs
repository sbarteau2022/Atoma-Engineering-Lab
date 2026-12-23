//! `om-loop --library URL` (packet LIB-PORT), driven through the command as
//! the program it is: the model's `library_query` call is answered by the
//! hosted library's client against the loopback byte-capture fixture of the
//! om-hosted tests (included here by path, so the library's REST surface has
//! one fixture), the answer is shown within the plan's bounds, recorded and
//! replayed with no network; each way the library fails is shown as fixed
//! text, recorded once and never retried; the key's value is in no output;
//! without the flag no request offers the tool; a dispatched child has the
//! tool only when the template names the library; every misuse is refused
//! before anything is written. The protocol peer is a conformance fixture,
//! not a model: the test chooses the replies. The capture fixture is not a
//! library server and is never presented as one.
//!
//! Provenance: written in this repository (2026-12-21, packet LIB-PORT). No
//! code from other repositories.

#[path = "../../../om-hosted/tests/common/mod.rs"]
mod hosted;

use super::common::*;
use super::dispatch as d;
use super::text_yield::{indexed, ok, read_run, refused, run_txt, task_file};
use hosted::{answer, capture, point_json, query_bodies, snapshot};
use om_harness::ir::harness_loop::{
    Disposition, EntryKind, LibraryAnswer, LibraryFault, LoopOutcome, LoopPlan, ToolTarget,
};
use om_harness::{replay_loop, DirStore};
use om_harness_model::dispatch::check_template_args;
use om_hosted::entry::ResearchEntry;
use om_ir::digest::Digest32;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::mpsc::Receiver;
use std::time::Duration;

/// Not a key of anything: a value the tests look for in every output.
const KEY: &str = "library-test-key-value";
const QUERY_CALL: &str = "call\tq1\tlibrary_query\t{\"query\":\"pump finding\"}";

fn lib_loop(peer: &Peer, out: &Path, task: &Path, extra: &[&str], env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(recorder_path());
    cmd.args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(out)
        .args(["--context-window", "8192", "--tokens-unlimited"])
        .args(extra)
        .arg(task);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.output().expect("om-loop did not start")
}

fn entry(source: &str, date: &str, receipt: u8, text: &str) -> ResearchEntry {
    ResearchEntry::new(source, date, Digest32([receipt; 32]), text, &[]).unwrap()
}

/// The requests the fixture received: exactly `n`, and nothing after them.
fn requests(got: &Receiver<Vec<u8>>, n: usize) -> Vec<String> {
    let all = (0..n)
        .map(|_| String::from_utf8(got.recv_timeout(Duration::from_secs(5)).unwrap()).unwrap())
        .collect();
    assert!(got.recv_timeout(Duration::from_millis(200)).is_err());
    all
}

/// The names of the tools a recorded request offers.
fn offered(peer: &Peer, n: usize) -> Vec<String> {
    let body: serde_json::Value = serde_json::from_slice(&peer.request_body(n)).unwrap();
    body["tools"].as_array().map_or(Vec::new(), |tools| {
        tools
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap().to_string())
            .collect()
    })
}

/// The text the model was shown as the result of its first tool call, read
/// from the request that followed.
fn tool_result(peer: &Peer, n: usize) -> String {
    let body: serde_json::Value = serde_json::from_slice(&peer.request_body(n)).unwrap();
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "tool")
        .unwrap_or_else(|| panic!("request {n} holds no tool result: {body}"))["content"]
        .as_str()
        .unwrap()
        .to_string()
}

fn dispositions(log: &om_harness::LoopLog) -> Vec<Disposition> {
    log.entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t.calls.iter().map(|c| c.disposition.clone())),
            _ => None,
        })
        .flatten()
        .collect()
}

fn outcome(log: &om_harness::LoopLog) -> LoopOutcome {
    match log.entries().last().unwrap().body().kind {
        EntryKind::Close { outcome, .. } => outcome,
        ref other => panic!("{other:?}"),
    }
}

/// Every output of a run: what it printed and every file it wrote.
fn no_key(result: &Output, out: &Path) {
    let has = |b: &[u8]| b.windows(KEY.len()).any(|w| w == KEY.as_bytes());
    assert!(!has(&result.stdout), "the key is in stdout");
    assert!(!has(&result.stderr), "the key is in stderr");
    for (path, bytes) in snapshot(out) {
        assert!(!has(&bytes), "the key is in {}", path.display());
    }
}

fn library_decisions(out: &Path) -> Vec<(om_telemetry::DecisionKind, String, Option<i64>)> {
    om_telemetry::project_folder(out)
        .unwrap()
        .decisions
        .iter()
        .filter(|d| {
            matches!(
                d.kind,
                om_telemetry::DecisionKind::LibraryAnswered
                    | om_telemetry::DecisionKind::LibraryFailed
            )
        })
        .map(|d| (d.kind, d.choice.clone(), d.arg))
        .collect()
}

/// The headline: with `--library`, the model's query is sent once as two
/// reads, the answer is shown with each hit's source, date read and
/// receipt, the plan is version 16 with the library's identity and host,
/// `run.txt` names the variable of the key and never its value, the run
/// replays from its files with no library, and a replay whose stored
/// answer is gone is an error naming the entry.
#[test]
fn a_query_is_answered_shown_recorded_and_replayed_with_no_network() {
    let a = entry(
        "https://a.example/one",
        "2026-12-19",
        3,
        "the pump moves water",
    );
    let b = entry(
        "https://b.example/two",
        "2026-12-20",
        4,
        "the valve holds it",
    );
    let (first, second) = query_bodies(&[point_json(&a, &[]), point_json(&b, &[])]);
    let (port, got) = capture(vec![answer(200, &first), answer(200, &second)]);
    let peer = Peer::start(&[QUERY_CALL, "finish-call"]);
    let dir = TempDir::new("library-answered");
    let task = task_file(&dir);
    let out = dir.path().join("run");
    let url = format!("http://127.0.0.1:{port}");
    let result = lib_loop(
        &peer,
        &out,
        &task,
        &[
            "--library",
            &url,
            "--library-collection",
            "research",
            "--key-env",
            "OM_LOOP_TEST_LIBRARY_KEY",
        ],
        &[("OM_LOOP_TEST_LIBRARY_KEY", KEY)],
    );
    ok(&result);

    // The wire: two reads, each once, the default bound of 8 hits, the key
    // in its header.
    let sent = requests(&got, 2);
    assert!(
        sent[0].starts_with("POST /collections/research/points/query HTTP/1.1\r\n"),
        "{}",
        sent[0]
    );
    assert!(sent[0].contains("\"text\":\"pump finding\""), "{}", sent[0]);
    assert!(sent[0].contains("\"limit\":8,"), "{}", sent[0]);
    assert!(
        sent[1].starts_with("POST /collections/research/points/scroll HTTP/1.1\r\n"),
        "{}",
        sent[1]
    );
    for r in &sent {
        assert!(r.contains(&format!("api-key: {KEY}\r\n")), "{r}");
    }
    // The key went there and nowhere else.
    no_key(&result, &out);

    // The tool was offered, and its result is the answer as the library
    // gave it.
    assert!(offered(&peer, 1).contains(&"library_query".to_string()));
    let shown = tool_result(&peer, 2);
    assert!(
        shown.starts_with("library: hits=2 (answer sha256="),
        "{shown}"
    );
    assert!(shown.contains(", bound=8192 bytes)"), "{shown}");
    for want in [
        format!(
            "\n[1 source=\"https://a.example/one\" date_read=\"2026-12-19\" receipt={}]\nthe pump moves water",
            Digest32([3; 32])
        ),
        format!(
            "\n[2 source=\"https://b.example/two\" date_read=\"2026-12-20\" receipt={}]\nthe valve holds it",
            Digest32([4; 32])
        ),
    ] {
        assert!(shown.contains(&want), "{shown}");
    }

    // The plan, the chain and the replay from the files alone.
    let (plan, log) = read_run(&out);
    assert_eq!(&plan.encode()[12..14], &[16, 0]);
    let policy = plan.parts().policy.library.as_ref().unwrap();
    assert_eq!(policy.host, format!("127.0.0.1:{port}").into_bytes());
    assert_eq!((policy.max_hits, policy.max_shown_bytes), (8, 8192));
    assert!(matches!(
        plan.tool(b"library_query").unwrap().1.target,
        ToolTarget::LibraryQuery
    ));
    assert_eq!(outcome(&log), LoopOutcome::Finished);
    let calls = dispositions(&log);
    let Disposition::LibraryQueried {
        library,
        query,
        answer: stored,
        hits,
        shown: listed,
        ..
    } = calls[0].clone()
    else {
        panic!("{:?}", calls[0]);
    };
    assert_eq!(library, policy.library);
    assert_eq!((hits, listed), (2, 2));
    let store = out.join("store");
    assert_eq!(
        std::fs::read(store.join(query.to_string())).unwrap(),
        b"pump finding"
    );
    let kept =
        LibraryAnswer::decode(&std::fs::read(store.join(stored.to_string())).unwrap()).unwrap();
    assert_eq!(kept.hits.len(), 2);
    assert_eq!(kept.hits[1].source, b"https://b.example/two");
    assert!(
        shown.contains(&format!("(answer sha256={stored},")),
        "{shown}"
    );

    let text = run_txt(&out);
    assert!(text.contains("replay: the same chain"), "{text}");
    assert!(text.contains("faults: 0\n"), "{text}");
    assert!(
        text.contains(&format!(
            "library: host=127.0.0.1:{port} tls=false collection=research identity={library} max_hits=8 max_shown_bytes=8192 key_env=OM_LOOP_TEST_LIBRARY_KEY queries_asked=1\n"
        )),
        "{text}"
    );

    assert_eq!(
        library_decisions(&out),
        vec![(
            om_telemetry::DecisionKind::LibraryAnswered,
            "queried".to_string(),
            Some(2)
        )]
    );
    indexed(&dir, &out);

    // A replay that would need the network is an error naming the entry.
    std::fs::remove_file(store.join(stored.to_string())).unwrap();
    let e = match replay_loop(&plan, &log, &mut DirStore::open(&store).unwrap()) {
        Ok(_) => panic!("a replay with no stored answer passed"),
        Err(e) => e.to_string(),
    };
    assert!(
        e.contains("the store does not hold a library answer the log names, and replay asks no network (entry="),
        "{e}"
    );
    assert!(e.contains(&format!("answer={stored}")), "{e}");
}

/// Each way the library fails is shown as the fixed text of its kind,
/// recorded with the library's words in `run.txt`'s faults, asked exactly
/// the calls made before the failure and never again; the run goes on to
/// its finish and replays. No output holds the key, though the server's
/// error answer does.
#[test]
fn a_library_fault_is_shown_recorded_and_the_run_goes_on() {
    let good = entry(
        "https://a.example/one",
        "2026-12-19",
        3,
        "the pump moves water",
    );
    let three = query_bodies(&[
        point_json(&good, &[]),
        point_json(&entry("https://b.example/2", "2026-12-19", 4, "b"), &[]),
        point_json(&entry("https://c.example/3", "2026-12-19", 5, "c"), &[]),
    ])
    .0;
    let dead = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    type Case = (
        &'static str,
        Option<Vec<Vec<u8>>>,
        LibraryFault,
        &'static str,
        &'static str,
    );
    let cases: Vec<Case> = vec![
        (
            "dead",
            None,
            LibraryFault::Unreachable,
            "error: the library gave no answer: it could not be reached (unreachable). The query was asked once and is not retried by the harness.",
            "cannot connect",
        ),
        (
            "status",
            Some(vec![answer(
                401,
                &format!("{{\"status\":{{\"error\":\"Invalid api-key: {KEY}\"}}}}"),
            )]),
            LibraryFault::Refused,
            "error: the library gave no answer: it answered an error status (refused). The query was asked once and is not retried by the harness.",
            "status=401",
        ),
        (
            "not-json",
            Some(vec![answer(200, "<html>a proxy's page</html>")]),
            LibraryFault::BadReply,
            "error: the library gave no answer: its reply was not one the harness can read (bad_reply). The query was asked once and is not retried by the harness.",
            "the answer is not JSON",
        ),
        (
            "too-many",
            Some(vec![answer(200, &three)]),
            LibraryFault::BadReply,
            "error: the library gave no answer: its reply was not one the harness can read (bad_reply). The query was asked once and is not retried by the harness.",
            "more points than were asked for",
        ),
    ];
    for (tag, answers, fault, shown_text, words) in cases {
        let n = answers.as_ref().map_or(0, Vec::len);
        let (port, got) = match answers {
            Some(a) => {
                let (port, got) = capture(a);
                (port, Some(got))
            }
            None => (dead, None),
        };
        let peer = Peer::start(&[QUERY_CALL, "finish-call"]);
        let dir = TempDir::new(&format!("library-fault-{tag}"));
        let task = task_file(&dir);
        let out = dir.path().join("run");
        let url = format!("http://127.0.0.1:{port}");
        let result = lib_loop(
            &peer,
            &out,
            &task,
            &[
                "--library",
                &url,
                "--library-collection",
                "research",
                "--library-hits",
                "2",
                "--key-env",
                "OM_LOOP_TEST_LIBRARY_KEY",
            ],
            &[("OM_LOOP_TEST_LIBRARY_KEY", KEY)],
        );
        ok(&result);
        if let Some(got) = &got {
            // Exactly the calls made before the failure: nothing retried.
            assert_eq!(requests(got, n).len(), n, "{tag}");
        }
        no_key(&result, &out);
        assert_eq!(tool_result(&peer, 2), shown_text, "{tag}");
        let (plan, log) = read_run(&out);
        assert_eq!(outcome(&log), LoopOutcome::Finished, "{tag}");
        let calls = dispositions(&log);
        match &calls[0] {
            Disposition::LibraryFailed {
                library,
                fault: got_fault,
                ..
            } => {
                assert_eq!(*got_fault, fault, "{tag}");
                assert_eq!(
                    *library,
                    plan.parts().policy.library.as_ref().unwrap().library
                );
            }
            other => panic!("{tag}: {other:?}"),
        }
        let text = run_txt(&out);
        assert!(text.contains("replay: the same chain"), "{tag}: {text}");
        assert!(text.contains("faults: 1\n"), "{tag}: {text}");
        let line = text
            .lines()
            .find(|l| l.starts_with("fault: "))
            .unwrap_or_else(|| panic!("{tag}: {text}"));
        assert!(line.contains("ToolCall"), "{tag}: {line}");
        assert!(line.contains(words), "{tag}: {line}");
        assert!(line.contains(fault.word()), "{tag}: {line}");
        assert!(text.contains(" queries_asked=1\n"), "{tag}: {text}");
        assert_eq!(
            library_decisions(&out),
            vec![(
                om_telemetry::DecisionKind::LibraryFailed,
                fault.word().to_string(),
                None
            )],
            "{tag}"
        );
        indexed(&dir, &out);
    }
}

/// The two bounds are the plan's: `--library-hits 2` is the limit on the
/// wire, and `--library-bytes 512` is the longest text one answer is shown
/// as, with what was left out counted in the text.
#[test]
fn the_hit_and_byte_bounds_are_the_plan_s() {
    let long = "finding ".repeat(40);
    let a = entry("https://a.example/one", "2026-12-19", 3, &long);
    let b = entry("https://b.example/two", "2026-12-20", 4, &long);
    let (first, second) = query_bodies(&[point_json(&a, &[]), point_json(&b, &[])]);
    let (port, got) = capture(vec![answer(200, &first), answer(200, &second)]);
    let peer = Peer::start(&[QUERY_CALL, "finish-call"]);
    let dir = TempDir::new("library-bounds");
    let task = task_file(&dir);
    let out = dir.path().join("run");
    let url = format!("http://127.0.0.1:{port}");
    ok(&lib_loop(
        &peer,
        &out,
        &task,
        &[
            "--library",
            &url,
            "--library-collection",
            "research",
            "--library-hits",
            "2",
            "--library-bytes",
            "512",
        ],
        &[],
    ));
    let sent = requests(&got, 2);
    assert!(sent[0].contains("\"limit\":2,"), "{}", sent[0]);
    assert!(!sent[0].contains("api-key"), "{}", sent[0]);
    let shown = tool_result(&peer, 2);
    assert!(shown.len() <= 512, "{} bytes: {shown}", shown.len());
    assert!(shown.contains("bound=512 bytes)"), "{shown}");
    assert!(shown.contains(" text_bytes=320 cut]\n"), "{shown}");
    assert!(
        shown.ends_with("\n[omitted: 1 of 2 hits beyond the byte bound]"),
        "{shown}"
    );
    let (plan, log) = read_run(&out);
    let policy = plan.parts().policy.library.as_ref().unwrap();
    assert_eq!((policy.max_hits, policy.max_shown_bytes), (2, 512));
    match &dispositions(&log)[0] {
        Disposition::LibraryQueried { hits, shown, .. } => assert_eq!((*hits, *shown), (2, 1)),
        other => panic!("{other:?}"),
    }
    let text = run_txt(&out);
    assert!(
        text.contains(" max_hits=2 max_shown_bytes=512 key_env=none queries_asked=1\n"),
        "{text}"
    );
}

/// Without `--library` no request offers the tool, a call to it is a call
/// to a tool the plan does not hold, the plan is not version 16 and names
/// no library, and `run.txt` has no library line.
#[test]
fn without_the_flag_the_tool_is_absent() {
    let peer = Peer::start(&[QUERY_CALL, "finish-call"]);
    let dir = TempDir::new("library-absent");
    let task = task_file(&dir);
    let out = dir.path().join("run");
    ok(&lib_loop(&peer, &out, &task, &[], &[]));
    for n in 1..=2 {
        assert!(
            !offered(&peer, n).contains(&"library_query".to_string()),
            "request {n}"
        );
    }
    let (plan, log) = read_run(&out);
    let bytes = std::fs::read(out.join("plan.bin")).unwrap();
    assert_ne!(&bytes[12..14], &[16, 0]);
    assert!(!bytes.windows(13).any(|w| w == b"library_query"));
    assert!(plan.parts().policy.library.is_none());
    assert!(plan.tool(b"library_query").is_none());
    assert!(
        matches!(dispositions(&log)[0], Disposition::Refused(_)),
        "{:?}",
        dispositions(&log)[0]
    );
    assert!(library_decisions(&out).is_empty());
    assert!(!run_txt(&out).contains("library"), "{}", run_txt(&out));
}

/// Every misuse of the library options is refused by name before anything
/// is written, and nothing is sent to the model or to a library.
#[test]
fn every_misuse_of_the_library_options_is_refused_before_anything_is_written() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("library-refused");
    let task = task_file(&dir);
    let ca = dir.path().join("roots.pem");
    std::fs::write(&ca, "not read").unwrap();
    let ca = ca.to_str().unwrap().to_string();
    let lib = [
        "--library",
        "http://127.0.0.1:9",
        "--library-collection",
        "research",
    ];
    let with =
        |more: &[&str]| -> Vec<String> { lib.iter().chain(more).map(|s| s.to_string()).collect() };
    let only = |more: &[&str]| -> Vec<String> { more.iter().map(|s| s.to_string()).collect() };
    let cases: Vec<(Vec<String>, i32, &str)> = vec![
        (
            only(&["--library-collection", "research"]),
            2,
            "--library-collection needs --library: it is of the hosted library's endpoint",
        ),
        (
            only(&["--key-env", "OM_LOOP_TEST_LIBRARY_KEY"]),
            2,
            "--key-env needs --library: it is of the hosted library's endpoint",
        ),
        (
            only(&["--ca", &ca]),
            2,
            "--ca needs --library: it is of the hosted library's endpoint",
        ),
        (
            only(&["--library-hits", "4"]),
            2,
            "--library-hits needs --library: it is of the hosted library's endpoint",
        ),
        (
            only(&["--library-bytes", "512"]),
            2,
            "--library-bytes needs --library: it is of the hosted library's endpoint",
        ),
        (
            only(&["--library-timeout-ms", "100"]),
            2,
            "--library-timeout-ms needs --library: it is of the hosted library's endpoint",
        ),
        (
            only(&["--library", "http://127.0.0.1:9"]),
            2,
            "--library needs --library-collection, the collection the queries are asked of",
        ),
        (
            with(&["--library", "http://127.0.0.1:10"]),
            2,
            "--library is given twice; a run reads one library",
        ),
        (
            with(&["--legacy-history"]),
            2,
            "--library and --legacy-history: the library tool is of plan version 16, which --legacy-history does not build",
        ),
        (
            with(&["--pre-live-plan"]),
            2,
            "--library and --pre-live-plan: the library tool is of plan version 16, which --pre-live-plan does not build",
        ),
        (with(&["--library-hits", "0"]), 2, "--library-hits is outside 1 to 64 (given 0)"),
        (with(&["--library-hits", "65"]), 2, "--library-hits is outside 1 to 64 (given 65)"),
        (
            with(&["--library-bytes", "255"]),
            2,
            "--library-bytes is outside 256 to 262144 (given 255)",
        ),
        (
            with(&["--library-bytes", "262145"]),
            2,
            "--library-bytes is outside 256 to 262144 (given 262145)",
        ),
        (
            with(&["--library-timeout-ms", "0"]),
            2,
            "--library-timeout-ms is outside 1 to 600000 (given 0)",
        ),
        (
            with(&["--library-timeout-ms", "600001"]),
            2,
            "--library-timeout-ms is outside 1 to 600000 (given 600001)",
        ),
        // The endpoint's own rules, held when the run opens the library.
        (
            only(&["--library", "http://192.0.2.1:6333", "--library-collection", "research"]),
            1,
            "plain http:// is allowed to a loopback host only; a remote host needs https:// (flag=--library, host=192.0.2.1)",
        ),
        (
            only(&["--library", "ftp://127.0.0.1:9", "--library-collection", "research"]),
            1,
            "the scheme is not https:// (or http:// to a loopback host) (flag=--library)",
        ),
        (
            with(&["--key-env", "OM_LOOP_TEST_LIBRARY_KEY_UNSET"]),
            1,
            "the key's variable is not set (env=OM_LOOP_TEST_LIBRARY_KEY_UNSET)",
        ),
        (
            with(&["--ca", &ca]),
            1,
            "a trust root file was given for a plain loopback endpoint",
        ),
        (
            only(&["--library", "http://127.0.0.1:9", "--library-collection", "no/slash"]),
            1,
            "a collection name is 1 to 64 letters, digits, '_' or '-'",
        ),
    ];
    for (n, (flags, code, want)) in cases.into_iter().enumerate() {
        let out = dir.path().join(format!("run-{n}"));
        let flags: Vec<&str> = flags.iter().map(String::as_str).collect();
        let e = refused(&lib_loop(&peer, &out, &task, &flags, &[]), code);
        assert!(e.contains(want), "case {n} {flags:?}: {e}");
        assert!(!out.exists(), "case {n} {flags:?} wrote {}", out.display());
    }
    // The bounds' ends are taken.
    for (n, more) in [
        ["--library-hits", "1", "--library-bytes", "256"],
        ["--library-hits", "64", "--library-bytes", "262144"],
    ]
    .iter()
    .enumerate()
    {
        let peer = Peer::start(&["finish-call"]);
        let out = dir.path().join(format!("edge-{n}"));
        let flags = with(more);
        let flags: Vec<&str> = flags.iter().map(String::as_str).collect();
        ok(&lib_loop(&peer, &out, &task, &flags, &[]));
    }
    // Nothing reached the model in any refused case.
    assert!(!peer.dir.path().join("requests/request-1.bin").exists());
}

/// An `https://` library: without the cargo feature `hosted-tls` it is
/// refused naming the feature, before anything is written.
#[cfg(not(feature = "hosted-tls"))]
#[test]
fn an_https_library_without_the_tls_feature_is_refused_naming_it() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("library-https");
    let task = task_file(&dir);
    let out = dir.path().join("run");
    let e = refused(
        &lib_loop(
            &peer,
            &out,
            &task,
            &[
                "--library",
                "https://library.example",
                "--library-collection",
                "research",
            ],
            &[],
        ),
        1,
    );
    assert!(
        e.contains("this build has no TLS; rebuild with the cargo feature `tls` (om-hosted) or `hosted-tls` (om-harness-model) (flag=--library, feature=tls, host=library.example)"),
        "{e}"
    );
    assert!(!out.exists());
}

/// A dispatch template may name the library and its bounds, and may not
/// name a trust root file.
#[test]
fn a_template_takes_the_library_options_and_refuses_a_trust_root_file() {
    let args = |a: &[&str]| -> Vec<String> { a.iter().map(|s| s.to_string()).collect() };
    check_template_args(&args(&[
        "--library",
        "http://127.0.0.1:6333",
        "--library-collection",
        "research",
        "--library-hits",
        "4",
        "--library-bytes",
        "1024",
        "--library-timeout-ms",
        "500",
        "--key-env",
        "LIB_KEY",
    ]))
    .unwrap();
    let e = check_template_args(&args(&["--ca", "roots.pem"])).unwrap_err();
    assert!(e.contains("--ca"), "{e}");
    assert!(
        e.contains(
            "a trust root file is a path on this machine and a child's argument list names none"
        ),
        "{e}"
    );
}

/// Sub-agent runs get no library tool unless the template names it: the
/// same dispatch without and with the library options in the template. In
/// the first no child's plan holds the tool or a library policy; in the
/// second every child's does, with the template's bound. No child queries,
/// so nothing listens at the library's address.
#[test]
fn a_dispatched_child_has_the_library_tool_only_when_the_template_names_it() {
    let dir = TempDir::new("library-dispatch");
    let root = d::repo(dir.path());
    let decomp = d::decomposition(dir.path(), &root, d::SLICES);
    let tasks = [("packet-a", d::TASK_A), ("packet-b", d::TASK_B)];
    let plans = |out: &Path| -> Vec<LoopPlan> {
        ["packet-a", "packet-b"]
            .iter()
            .map(|name| {
                let p = out.join("slices").join(name).join("run/plan.bin");
                LoopPlan::decode(&std::fs::read(p).unwrap()).unwrap()
            })
            .collect()
    };

    let peer = d::RoutedPeer::start(&[
        (d::ALPHA, d::edits(d::A_SCRIPT)),
        (d::BRAVO, d::edits(d::B_SCRIPT)),
    ]);
    let tpl = d::template_with(dir.path(), "plain.template", &peer.base(), 120, &tasks, &[]);
    let out = dir.path().join("plain");
    let o = d::dispatch(&root, &decomp, &tpl, &out, &[]);
    assert_eq!(d::code(&o), 0, "{}", d::shown(&o));
    for plan in plans(&out) {
        assert!(plan.parts().policy.library.is_none());
        assert!(plan.tool(b"library_query").is_none());
        assert_ne!(&plan.encode()[12..14], &[16, 0]);
    }

    let peer = d::RoutedPeer::start(&[
        (d::ALPHA, d::edits(d::A_SCRIPT)),
        (d::BRAVO, d::edits(d::B_SCRIPT)),
    ]);
    let tpl = d::template_with(
        dir.path(),
        "library.template",
        &peer.base(),
        120,
        &tasks,
        &[
            "--library",
            "http://127.0.0.1:9",
            "--library-collection",
            "research",
            "--library-hits",
            "3",
        ],
    );
    let out = dir.path().join("with-library");
    let o = d::dispatch(&root, &decomp, &tpl, &out, &[]);
    assert_eq!(d::code(&o), 0, "{}", d::shown(&o));
    for plan in plans(&out) {
        let policy = plan.parts().policy.library.as_ref().unwrap();
        assert_eq!(policy.host, b"127.0.0.1:9");
        assert_eq!(policy.max_hits, 3);
        assert!(matches!(
            plan.tool(b"library_query").unwrap().1.target,
            ToolTarget::LibraryQuery
        ));
        assert_eq!(&plan.encode()[12..14], &[16, 0]);
    }
    om_harness_model::dispatch::verify(&out).unwrap();
}
