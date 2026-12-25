//! A run started from the app: `om-ares serve` as the program it is, starting
//! this crate's `om-loop` on a plan of its library, against a protocol peer.
//!
//! Provenance: written in this repository (packet EDGE-5, 2026-12-25).

use super::common::*;
use super::coord_runs::copy_tree;
use om_ares::acts::{Acts, How};
use om_ares::view::{
    from_json, Digest, EdgeError, EdgeInfo, LegVerdict, LogName, ReceiptView, ReplayVerdict,
    RunList, RunState, RunStatus, StopBy, View,
};
use om_coord::CoordLog;
use om_harness::LoopLog;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// Who may sign in, by name; anything else is sent as the token itself.
const VIEWER: &str = "vic";
const ANN: &str = "ann";
const BOB: &str = "bob";
const OLGA: &str = "olga";
/// What the edge has in its environment and no run may have.
const SECRET: &str = "OM_TEST_SECRET_OF_THE_EDGE";

struct Home {
    dir: TempDir,
}

impl Home {
    fn new(tag: &str) -> Home {
        let dir = TempDir::new(tag);
        let own = std::fs::Permissions::from_mode(0o700);
        for d in ["root", "plans"] {
            std::fs::create_dir(dir.path().join(d)).unwrap();
            std::fs::set_permissions(dir.path().join(d), own.clone()).unwrap();
        }
        // The tokens as a person makes them.
        for (role, name) in [
            ("operator", ANN),
            ("operator", BOB),
            ("owner", OLGA),
            ("viewer", VIEWER),
        ] {
            let o = Command::new(om_server_path())
                .args(["auth-issue", "principals", "--role", role])
                .args(["--name", name, "--new-token", &format!("token-{name}")])
                .current_dir(dir.path())
                .output()
                .unwrap();
            assert!(o.status.success(), "{o:?}");
        }
        // The program: the real one, behind two lines that write down the
        // environment it was given.
        let program = format!(
            "#!/bin/sh\nenv > '{}/env.'\"$2\"\nexec '{}' \"$@\"\n",
            dir.path().display(),
            recorder_path().display()
        );
        write(dir.path(), "om-loop", &program);
        std::fs::set_permissions(dir.path().join("om-loop"), own).unwrap();
        Home { dir }
    }

    fn plan(&self, name: &str, peer: &Peer, wall: u64, more: &[&str]) -> &Home {
        let mut text = format!("om-loop dispatch template v2\nwall-seconds {wall}\n");
        let base = peer.base();
        let fixed = [
            "--endpoint",
            &base,
            "--model",
            "peer-model",
            "--context-window",
            "8192",
            "--tokens-unlimited",
        ];
        for a in fixed.iter().chain(more) {
            text += &format!("arg {a}\n");
        }
        let file = self.dir.path().join("plans").join(name);
        std::fs::write(&file, text).unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        self
    }

    fn command(&self) -> Command {
        // One log of sign-ins for each edge: a log is written once.
        static LOGS: AtomicU32 = AtomicU32::new(0);
        let log = format!("auth-{}.log", LOGS.fetch_add(1, Ordering::Relaxed));
        let mut c = Command::new(om_ares_path());
        c.args(["serve", "--listen", "127.0.0.1:0", "--root", "root"])
            .args(["--principals", "principals", "--auth-log", &log])
            .args(["--plans", "plans", "--om-loop", "om-loop"])
            .env(SECRET, "1")
            .current_dir(self.dir.path());
        c
    }

    fn serve(&self) -> Edge {
        let mut child = self
            .command()
            .stderr(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        let mut said = Vec::new();
        let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let at = loop {
            let line = lines.next().unwrap_or_else(|| panic!("{said:?}")).unwrap();
            if let Some((_, rest)) = line.split_once("listening on http://") {
                break rest.split(' ').next().unwrap().to_string();
            }
            said.push(line);
        };
        // What it says later is read, so that it is never kept waiting.
        std::thread::spawn(move || lines.for_each(|l| eprintln!("{}", l.unwrap_or_default())));
        let token = |name: &str| {
            let file = self.dir.path().join(format!("token-{name}"));
            (name.to_string(), std::fs::read_to_string(file).unwrap())
        };
        Edge {
            child,
            at,
            said,
            tokens: [ANN, BOB, OLGA, VIEWER].map(token).into(),
        }
    }

    /// What an edge that is not to start says. One that serves is stopped.
    fn refused(&self) -> String {
        let mut child = self.command().stderr(Stdio::piped()).spawn().unwrap();
        let since = Instant::now();
        while child.try_wait().unwrap().is_none() {
            if since.elapsed() > Duration::from_secs(20) {
                child.kill().unwrap();
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let o = child.wait_with_output().unwrap();
        let said = String::from_utf8(o.stderr).unwrap();
        assert_eq!(o.status.code(), Some(1), "{said}");
        said
    }

    /// The acts, read from a copy: a process that another test starts may
    /// hold for a moment what is open here, and with it the log's lock.
    fn acts(&self) -> Acts {
        let copy = self.dir.path().join("edge-copy.log");
        std::fs::copy(self.dir.path().join("root/edge.log"), &copy).unwrap();
        Acts::open(&copy).unwrap()
    }
}

struct Edge {
    child: Child,
    at: String,
    said: Vec<String>,
    tokens: HashMap<String, String>,
}

impl Drop for Edge {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Edge {
    fn ask(&self, who: &str, line: &str, more: &str, body: &[u8]) -> (u16, String) {
        let token = self.tokens.get(who).map_or(who, |t| t.trim_end());
        let mut s = TcpStream::connect(&self.at).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        let head = format!(
            "{line} HTTP/1.1\r\nhost: {}\r\nauthorization: Bearer {token}\r\nconnection: close\r\n{more}\r\n",
            self.at
        );
        s.write_all(head.as_bytes()).unwrap();
        // It may answer before it has read all of the body.
        let _ = s.write_all(body);
        let mut all = Vec::new();
        let _ = s.read_to_end(&mut all);
        let text = String::from_utf8(all).unwrap();
        let (head, body) = text.split_once("\r\n\r\n").unwrap();
        (head[9..12].parse().unwrap(), body.to_string())
    }

    fn get<T: View>(&self, path: &str) -> T {
        let (status, body) = self.ask(VIEWER, &format!("GET {path}"), "", b"");
        assert_eq!(status, 200, "{body}");
        from_json(body.as_bytes()).unwrap()
    }

    fn post(&self, token: &str, body: &str) -> (u16, String) {
        let head = format!(
            "content-type: application/json\r\ncontent-length: {}\r\n",
            body.len()
        );
        self.ask(token, "POST /v1/runs", &head, body.as_bytes())
    }

    fn plan(&self, name: &str) -> Digest {
        let e: EdgeInfo = self.get("/v1/edge");
        e.plans.iter().find(|p| p.name == name).unwrap().digest
    }

    /// Starts a run and gives its id.
    fn start(&self, token: &str, plan: &str) -> String {
        let (status, body) = self.post(token, &ask(&self.plan(plan), "do it"));
        assert_eq!(status, 202, "{body}");
        let s: RunStatus = from_json(body.as_bytes()).unwrap();
        assert_eq!(s.summary.state, RunState::Starting);
        assert!(s.agents.is_empty() && !s.seat);
        Digest(s.summary.id.0).to_string()
    }

    fn state(&self, id: &str) -> RunState {
        self.get::<RunStatus>(&format!("/v1/runs/{id}"))
            .summary
            .state
    }

    /// The first state of `id` that `is` one asked for.
    fn until(&self, id: &str, is: impl Fn(&RunState) -> bool) -> RunState {
        let since = Instant::now();
        loop {
            let state = self.state(id);
            if is(&state) {
                return state;
            }
            assert!(since.elapsed() < Duration::from_secs(60), "{state:?}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn over(&self, id: &str) -> RunState {
        self.until(id, |s| !matches!(s, RunState::Starting | RunState::Running))
    }

    /// Stops it as a process manager does.
    fn stop(mut self) {
        let pid = self.child.id().to_string();
        assert!(Command::new("kill").arg(&pid).status().unwrap().success());
        assert!(self.child.wait().unwrap().success());
    }
}

fn ask(plan: &Digest, task: &str) -> String {
    format!(r#"{{"plan":"{plan}","task":"{task}","seat":false}}"#)
}

fn refused(got: (u16, String)) -> (u16, String, Option<String>) {
    let e: EdgeError = from_json(got.1.as_bytes()).unwrap_or_else(|e| panic!("{e}: {got:?}"));
    (got.0, e.code, e.hole)
}

#[test]
fn a_run_started_from_the_app_closes_and_is_a_run_like_any_other() {
    let call = "call\tc1\tshell\t{\"script\":\"echo hello > a.txt\"}";
    let peer = Peer::start(&[call, "finish-call", call, "finish-call"]);
    let home = Home::new("app-start");
    home.plan("small.txt", &peer, 60, &[]);
    let s = home.serve();
    // What is put there later is not what the edge read.
    home.plan("small.txt", &peer, 60, &["--unjailed-shell"]);
    let id = s.start(ANN, "small");
    let state = s.over(&id);
    let ran = home
        .dir
        .path()
        .join("root/starts")
        .join(&id)
        .join("plan.txt");
    let ran = sha(&std::fs::read(ran).unwrap());
    assert_eq!(ran.0, s.plan("small").0);
    assert!(matches!(&state, RunState::Closed { .. }), "{state:?}");

    let status: RunStatus = s.get(&format!("/v1/runs/{id}"));
    assert_eq!(status.summary.library, Some(s.plan("small")));
    assert_eq!(status.summary.started_by, "ann");
    assert!(status.summary.plan.is_some() && status.events_head > 0);
    let list: RunList = s.get("/v1/runs");
    assert_eq!(list.runs, std::slice::from_ref(&status.summary));
    // Its events, a receipt of its record, and its replay.
    let (code, events) = s.ask(VIEWER, &format!("GET /v1/runs/{id}/events"), "", b"");
    assert!(
        code == 200 && events.contains("\"kind\":\"end\""),
        "{events}"
    );
    let entry = status.agents[0].chain_head;
    let receipt: ReceiptView = s.get(&format!("/v1/receipts/{entry}"));
    assert_eq!(
        (receipt.run, receipt.log.clone()),
        (status.summary.id, LogName::Loop)
    );
    let line = format!("POST /v1/runs/{id}/replay");
    assert_eq!(refused(s.ask(BOB, &line, "", b"")).0, 403);
    let (code, body) = s.ask(ANN, &line, "", b"");
    assert_eq!(code, 200, "{body}");
    let verdict: ReplayVerdict = from_json(body.as_bytes()).unwrap();
    assert!(
        verdict.legs.iter().all(|l| l.verdict != LegVerdict::Fail),
        "{verdict:?}"
    );

    // Another run of it is on the same plan, and neither the plan nor the name
    // its commands' executor goes by says where the run is.
    let second = s.start(BOB, "small");
    s.over(&second);
    let second: RunStatus = s.get(&format!("/v1/runs/{second}"));
    assert_eq!(second.summary.plan, status.summary.plan);
    let said = home.dir.path().join("root/runs").join(&id).join("run.txt");
    let said = std::fs::read_to_string(said).unwrap();
    assert!(said.contains(" label=run/work "), "{said}");
    assert_ne!(second.summary.id, status.summary.id);

    // The task reached the model, and nothing of the edge reached the run.
    assert!(String::from_utf8(peer.request_body(1))
        .unwrap()
        .contains("do it"));
    for word in ["check", "run"] {
        let env = std::fs::read_to_string(home.dir.path().join(format!("env.{word}"))).unwrap();
        let names: Vec<_> = env
            .lines()
            .filter_map(|l| l.split_once('='))
            .map(|l| l.0)
            .collect();
        assert!(names.contains(&"PATH"));
        // `PWD` and the like are the shell's of the wrapper.
        assert!(
            names
                .iter()
                .all(|n| ["PATH", "TMPDIR", "PWD", "OLDPWD", "SHLVL", "_"].contains(n)),
            "{env}"
        );
    }
    let before = s.state(&id);
    s.stop();
    let acts = home.acts();
    let run = &acts.started()[0];
    let request = ask(&run.library, "do it");
    assert_eq!(run.request.0, sha(request.as_bytes()).0);
    assert_eq!(
        run.program.0,
        sha(&std::fs::read(home.dir.path().join("om-loop")).unwrap()).0
    );
    assert!(matches!(run.ended, Some(How::Closed { .. })));
    drop(acts);
    // An edge that was gone before it wrote the end: the next one finds the
    // record whole. A run added after it stands after it in the list.
    let log = home.dir.path().join("root/edge.log");
    let whole = std::fs::read(&log).unwrap();
    let start = "om-ares-edge-acts".len() + 2;
    let len = u32::from_le_bytes(*whole[start..].first_chunk().unwrap()) as usize;
    std::fs::write(&log, &whole[..start + 4 + len + 32]).unwrap();
    home.plan("small.txt", &peer, 60, &[]);
    let s = home.serve();
    let left = s
        .said
        .iter()
        .any(|l| l.contains(&id) && l.contains("Closed"));
    assert!(left, "{:?}", s.said);
    assert_eq!(s.state(&id), before);
    let again: ReceiptView = s.get(&format!("/v1/receipts/{entry}"));
    assert_eq!(again, receipt);
    s.stop();
    let from = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/harness");
    copy_tree(
        &from.join("three-step"),
        &home.dir.path().join("root/runs/kept"),
    );
    let o = Command::new(om_ares_path())
        .args(["runs", "add", "--root", "root", "--principals"])
        .args(["principals", "--as", BOB, "kept"])
        .current_dir(home.dir.path())
        .output()
        .unwrap();
    assert!(o.status.success(), "{o:?}");
    let s = home.serve();
    assert!(s.said.iter().all(|l| !l.contains("without an end")));
    let runs = s.get::<RunList>("/v1/runs").runs;
    let by: Vec<_> = runs.iter().map(|r| r.started_by.as_str()).collect();
    assert_eq!(by, [ANN, BOB]);
    assert!(runs[1].library.is_none() && runs[1].plan.is_some());
}

#[test]
fn what_starts_no_run_leaves_no_entry() {
    let peer = Peer::start(&[]);
    let home = Home::new("app-refused");
    home.plan("small.txt", &peer, 60, &[]);
    let s = home.serve();
    let plan = s.plan("small");
    let good = ask(&plan, "do it");
    let no = |code: u16, word: &str, hole: Option<&str>| {
        (code, word.to_string(), hole.map(String::from))
    };
    assert_eq!(refused(s.post(VIEWER, &good)).0, 403);
    assert_eq!(
        refused(s.post("a-token-nobody-was-ever-given-0123456789", &good)).0,
        401
    );
    assert_eq!(
        refused(s.post(ANN, &ask(&Digest([1; 32]), "x"))),
        no(404, "no_such_plan", None)
    );
    assert_eq!(
        refused(s.post(ANN, &good.replace("false", "true"))),
        no(400, "body", Some("H-EDGE-COORD-01"))
    );
    for bad in [
        "",
        "{}",
        "[]",
        &good.replace("seat", "role"),
        &good.replace('}', r#","as":"olga"}"#),
        &format!("{good}{good}"),
    ] {
        assert_eq!(refused(s.post(ANN, bad)), no(400, "body", None), "{bad}");
    }
    let n = good.len();
    for fields in [
        format!("content-length: {n}\r\n"),
        format!("content-type: text/plain\r\ncontent-length: {n}\r\n"),
        format!("content-type: application/json\r\ncontent-type: application/json\r\ncontent-length: {n}\r\n"),
        format!("content-type: application/json\r\ncontent-encoding: gzip\r\ncontent-length: {n}\r\n"),
    ] {
        let got = s.ask(ANN, "POST /v1/runs", &fields, good.as_bytes());
        assert_eq!(refused(got), no(415, "media_type", None), "{fields}");
    }
    // Too long, said in the head and not said; and one that never comes.
    let json = "content-type: application/json\r\n";
    let long = format!("{json}content-length: 65537\r\n");
    assert_eq!(
        refused(s.ask(ANN, "POST /v1/runs", &long, b"")),
        no(413, "body", None)
    );
    let chunks = format!("{json}transfer-encoding: chunked\r\n");
    let body = format!("10001\r\n{}\r\n0\r\n\r\n", " ".repeat(0x10001));
    assert_eq!(
        refused(s.ask(ANN, "POST /v1/runs", &chunks, body.as_bytes())),
        no(413, "body", None)
    );
    let short = format!("{json}content-length: 9\r\n");
    assert_eq!(
        refused(s.ask(ANN, "POST /v1/runs", &short, b"{")),
        no(408, "body", None)
    );
    // The program is no longer the one that was named.
    let program = home.dir.path().join("om-loop");
    let was = std::fs::read(&program).unwrap();
    std::fs::write(&program, [&was[..], b"\n"].concat()).unwrap();
    assert_eq!(
        refused(s.post(ANN, &good)),
        no(503, "program_changed", None)
    );
    s.stop();
    assert_eq!(home.acts().next(), Ok(0));
    assert!(!home.dir.path().join("root/runs").exists());
    // A library that holds what may not be run is not served.
    std::fs::write(&program, was).unwrap();
    for (more, words) in [
        (&["--unjailed-shell"][..], "--unjailed-shell"),
        (&["--shell-env", "HOME"], "--shell-env"),
        (&["--api-key-env", "HOME"], "--api-key-env"),
        (&["--out", "elsewhere"], "--out"),
        (&["--no-such-option"], "--no-such-option"),
        (&["--model"], "small.txt"),
    ] {
        home.plan("small.txt", &peer, 60, more);
        let said = home.refused();
        assert!(
            said.contains("refuses a plan") && said.contains(words),
            "{said}"
        );
    }
}

#[test]
fn a_run_ends_at_its_wall_or_with_its_edge_and_no_more_than_four_are_open() {
    let peer = Peer::start(&["stall\t600000"; 8]);
    let home = Home::new("app-ends");
    home.plan("short.txt", &peer, 2, &[])
        .plan("long.txt", &peer, 600, &[]);
    let s = home.serve();
    let wall = s.start(ANN, "short");
    let long: Vec<_> = (0..3).map(|_| s.start(ANN, "long")).collect();
    assert_eq!(
        s.until(&long[0], |s| *s != RunState::Starting),
        RunState::Running
    );
    let more = refused(s.post(ANN, &ask(&s.plan("long"), "x")));
    assert_eq!((more.0, more.1.as_str()), (429, "runs"));
    // What is under way is not shown and not replayed, and another may start.
    for (who, line) in [
        (VIEWER, format!("GET /v1/runs/{}/events", long[0])),
        (ANN, format!("POST /v1/runs/{}/replay", long[0])),
    ] {
        let got = refused(s.ask(who, &line, "", b""));
        assert_eq!(
            got,
            (409, "not_closed".into(), Some("H-EDGE-LIVE-01".into()))
        );
    }
    s.start(BOB, "long");
    assert_eq!(s.over(&wall), RunState::Stopped { by: StopBy::Wall });
    let got = refused(s.ask(VIEWER, &format!("GET /v1/runs/{wall}/events"), "", b""));
    assert_eq!(got, (409, "not_closed".into(), None));
    // Its place is free again.
    let since = Instant::now();
    while s.post(ANN, &ask(&s.plan("long"), "x")).0 != 202 {
        assert!(since.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(20));
    }
    s.stop();
    let ends: Vec<_> = home.acts().started().iter().map(|s| s.ended).collect();
    assert_eq!(ends.len(), 6);
    assert_eq!(ends[0], Some(How::Wall));
    assert!(
        ends[1..]
            .iter()
            .all(|e| matches!(e, Some(How::EdgeStopped | How::Closed { .. }))),
        "{ends:?}"
    );
    let s = home.serve();
    assert_eq!(s.get::<RunList>("/v1/runs").runs.len(), 6);
    assert_eq!(s.state(&wall), RunState::Stopped { by: StopBy::Wall });
}

#[test]
fn a_library_that_is_not_plainly_one_is_not_served() {
    let peer = Peer::start(&[]);
    let home = Home::new("app-library");
    let plans = home.dir.path().join("plans");
    let said = || home.refused();
    assert!(said().contains("no plan is there"));
    home.plan("one.txt", &peer, 60, &[]);
    for name in ["two", ".two.txt", "t wo.txt"] {
        std::fs::copy(plans.join("one.txt"), plans.join(name)).unwrap();
        assert!(said().contains("a plan is a file NAME.txt"), "{name}");
        std::fs::remove_file(plans.join(name)).unwrap();
    }
    std::fs::copy(plans.join("one.txt"), plans.join("two.txt")).unwrap();
    assert!(said().contains("two plans are the same file"));
    std::fs::remove_file(plans.join("two.txt")).unwrap();
    std::os::unix::fs::symlink(plans.join("one.txt"), plans.join("two.txt")).unwrap();
    assert!(said().contains("two.txt"));
    std::fs::remove_file(plans.join("two.txt")).unwrap();
    std::fs::set_permissions(
        plans.join("one.txt"),
        std::fs::Permissions::from_mode(0o666),
    )
    .unwrap();
    assert!(said().contains("one.txt"));
    // A folder that is a link can be made another one at any time.
    std::fs::rename(&plans, home.dir.path().join("kept")).unwrap();
    std::os::unix::fs::symlink("kept", &plans).unwrap();
    assert!(said().contains("the name is a link"));
    std::fs::remove_file(&plans).unwrap();
    std::fs::rename(home.dir.path().join("kept"), &plans).unwrap();
    // A version 1 template, and one with a task of its own.
    let bad = |text: &str| {
        std::fs::remove_file(plans.join("one.txt")).unwrap();
        write(&plans, "one.txt", text);
        let own = std::fs::Permissions::from_mode(0o600);
        std::fs::set_permissions(plans.join("one.txt"), own).unwrap();
        said()
    };
    let first = "om-loop dispatch template v1\nwall-seconds 9\n";
    assert!(bad(first).contains("of version 2"));
    let task = "om-loop dispatch template v2\nwall-seconds 9\ntask a 1\nx\n";
    assert!(bad(task).contains("a task line is given"));
}

/// Killed, it writes nothing more: the next edge does, and nothing of the run
/// is left alive.
#[cfg(target_os = "linux")]
#[test]
fn a_killed_edge_takes_its_run_with_it_and_the_next_one_says_so() {
    let peer = Peer::start(&["stall\t600000"]);
    let home = Home::new("app-killed");
    home.plan("long.txt", &peer, 600, &[]);
    let mut s = home.serve();
    let id = s.start(ANN, "long");
    s.until(&id, |s| *s == RunState::Running);
    // The lock by which the next edge would know that it still goes.
    let said = home.dir.path().join("root/starts").join(&id).join("said");
    let locked = || std::fs::File::open(&said).unwrap().try_lock().is_err();
    assert!(locked());
    s.child.kill().unwrap();
    s.child.wait().unwrap();
    // While something of the run still goes, no edge starts.
    let going = std::fs::File::open(&said).unwrap();
    let since = Instant::now();
    while going.try_lock().is_err() {
        assert!(since.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(5));
    }
    let why = home.refused();
    assert!(why.contains("still going") && why.contains(&id), "{why}");
    drop(going);
    let s = home.serve();
    assert!(
        s.said
            .iter()
            .any(|l| l.contains(&id) && l.contains("EdgeStopped")),
        "{:?}",
        s.said
    );
    assert_eq!(s.state(&id), RunState::Stopped { by: StopBy::Edge });
    s.stop();
    assert_eq!(home.acts().started()[0].ended, Some(How::EdgeStopped));
    assert!(!locked());
}

/// A coordinated run, added and served: an entry of the coordinator's chain
/// and one of an agent's tap are each found in their own chain.
pub(super) fn the_edge_gives_receipts_of_each_chain(out: &Path, coord: &CoordLog, child: &LoopLog) {
    let peer = Peer::start(&[]);
    let home = Home::new("app-coord");
    home.plan("small.txt", &peer, 60, &[]);
    let runs = home.dir.path().join("root/runs");
    std::fs::create_dir(&runs).unwrap();
    std::fs::set_permissions(&runs, std::fs::Permissions::from_mode(0o700)).unwrap();
    copy_tree(out, &runs.join("run"));
    let o = Command::new(om_ares_path())
        .args(["runs", "add", "--root", "root", "--principals"])
        .args(["principals", "--as", ANN, "run"])
        .current_dir(home.dir.path())
        .output()
        .unwrap();
    assert!(o.status.success(), "{o:?}");
    let s = home.serve();
    let list: RunList = s.get("/v1/runs");
    let id = list.runs[0].id;
    let tap = LogName::Tap {
        agent: "packet-a".into(),
    };
    let coord: Vec<_> = coord.entries().iter().map(|e| e.digest().0).collect();
    let child: Vec<_> = child.entries().iter().map(|e| e.digest().0).collect();
    for (log, chain) in [(LogName::Coord, coord), (tap, child)] {
        for i in [0, chain.len() / 2, chain.len() - 1] {
            let r: ReceiptView = s.get(&format!("/v1/receipts/{}", Digest(chain[i])));
            assert_eq!((r.run, &r.log, r.place), (id, &log, i as u64));
            let path: Vec<_> = r.path.iter().map(|d| d.0).collect();
            assert_eq!((&path[..], r.head.0), (&chain[i..], *chain.last().unwrap()));
        }
    }
    s.stop();
}
