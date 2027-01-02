//! A run started from the app: `om-ares serve` as the program it is, starting
//! this crate's `om-loop` on a plan of its library, against a protocol peer.
//!
//! Provenance: written in this repository (packet EDGE-5, 2026-12-25).

use super::common::*;
use super::coord_runs::copy_tree;
use super::dispatch::{decomposition, repo, RoutedPeer, ALPHA, A_SCRIPT};
use om_ares::acts::{Acts, How};
use om_ares::view::{
    from_json, Digest, EdgeError, EdgeInfo, LegVerdict, LogName, ReceiptView, ReplayVerdict,
    RunList, RunState, RunStatus, SeatReceipt, StopBy, View,
};
use om_coord::CoordLog;
use om_harness::ir::harness_loop::bus::{CoordKind, SeatRefusal};
use om_harness::LoopLog;
use om_ir::digest::Digest32;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// Who may sign in, by name; anything else is sent as the token itself.
pub(super) const VIEWER: &str = "vic";
pub(super) const ANN: &str = "ann";
const BOB: &str = "bob";
const OLGA: &str = "olga";
/// What `dispatch::repo` stands for; `dispatch::decomposition` names it too.
const REPO_COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
/// What the edge has in its environment and no run may have.
const SECRET: &str = "OM_TEST_SECRET_OF_THE_EDGE";

pub(super) struct Home {
    pub(super) dir: TempDir,
    /// The folder of the page it serves, when it serves one.
    pub(super) app: Option<PathBuf>,
}

impl Home {
    pub(super) fn new(tag: &str) -> Home {
        let dir = TempDir::new(tag);
        let own = std::fs::Permissions::from_mode(0o700);
        for d in ["root", "plans", "logs"] {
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
        Home { dir, app: None }
    }

    pub(super) fn plan(&self, name: &str, peer: &Peer, wall: u64, more: &[&str]) -> &Home {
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

    /// A coordinated plan of one slice, whose person's seat is on. Its run
    /// works in the repository `repo` of this home.
    pub(super) fn coordinated(&self, name: &str, peer: &RoutedPeer, wall: u64) -> &Home {
        self.coordinated_with(name, peer, wall, &[])
    }

    /// The same, with these words of its policy replaced.
    pub(super) fn coordinated_with(
        &self,
        name: &str,
        peer: &RoutedPeer,
        wall: u64,
        policy: &[(&str, &str)],
    ) -> &Home {
        let dir = self.dir.path();
        let root = dir.join("repo");
        let root = if root.exists() { root } else { repo(dir) };
        let body = "slice packet-a\ninterior ledger.md\ninterior src/a.rs\nnew src/a/\n";
        let decomp = decomposition(dir, &root, body);
        let task = "MARKER-ALPHA: raise a() to ten and add the extra module.";
        let template = format!(
            "om-loop dispatch template v2\nwall-seconds 120\narg --endpoint\narg {}\narg --model\narg peer-model\narg --context-window\narg 8192\narg --tokens-unlimited\ntask packet-a {}\n{task}\n",
            peer.base(),
            task.len()
        );
        write(dir, "template.txt", &template);
        let mut coord = String::from("om-loop dispatch coord v1\nrepeat-window 16\nrepeat-count 9\nfailing-streak 16\ngrace-turns 8\nenvelope none\nanswerer rule\nredesign-bound 4\nwait-ms 0\non-silence own\nmax-redesigns 2\nsame-approach 2\nnudges on\ngoverned off\nseat on\n");
        for (from, to) in policy {
            assert!(coord.contains(from));
            coord = coord.replace(from, to);
        }
        write(dir, "coord.txt", &coord);
        let o = Command::new(recorder_path())
            .args(["template", "coordinated", "--workspace"])
            .arg(&root)
            .args(["--workspace-commit", REPO_COMMIT, "--decomposition"])
            .arg(&decomp)
            .args(["--template", "template.txt", "--coord", "coord.txt"])
            .args(["--wall-seconds", &wall.to_string()])
            .current_dir(dir)
            .output()
            .unwrap();
        assert!(o.status.success(), "{o:?}");
        let file = dir.join("plans").join(name);
        std::fs::write(&file, o.stdout).unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        self
    }

    pub(super) fn run(&self, id: &str) -> PathBuf {
        self.dir.path().join("root/runs").join(id)
    }

    fn command(&self, listen: &str) -> Command {
        // One log of sign-ins for each edge: a log is written once.
        static LOGS: AtomicU32 = AtomicU32::new(0);
        let log = format!("logs/auth-{}.log", LOGS.fetch_add(1, Ordering::Relaxed));
        let mut c = Command::new(om_ares_path());
        c.args(["serve", "--listen", listen, "--root", "root"])
            .args(["--principals", "principals", "--auth-log", &log])
            .args(["--plans", "plans", "--om-loop", "om-loop"])
            .env(SECRET, "1")
            .current_dir(self.dir.path());
        if let Some(app) = &self.app {
            c.arg("--app").arg(app);
        }
        c
    }

    pub(super) fn serve(&self) -> Edge {
        self.serve_at("127.0.0.1:0")
    }

    pub(super) fn serve_at(&self, listen: &str) -> Edge {
        let mut child = self
            .command(listen)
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
        let mut child = self
            .command("127.0.0.1:0")
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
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
    pub(super) fn acts(&self) -> Acts {
        let copy = self.dir.path().join("edge-copy.log");
        std::fs::copy(self.dir.path().join("root/edge.log"), &copy).unwrap();
        Acts::open(&copy).unwrap()
    }
}

pub(super) struct Edge {
    child: Child,
    pub(super) at: String,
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

    /// Follows the events of `id` from `last` on.
    fn follow(&self, who: &str, id: &str, last: Option<&str>) -> Stream {
        let token = self.tokens[who].trim_end();
        let mut s = TcpStream::connect(&self.at).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        let last = last.map_or(String::new(), |l| format!("last-event-id: {l}\r\n"));
        let head = format!(
            "GET /v1/runs/{id}/events HTTP/1.1\r\nhost: {}\r\nauthorization: Bearer {token}\r\nconnection: close\r\n{last}\r\n",
            self.at
        );
        s.write_all(head.as_bytes()).unwrap();
        let mut from = BufReader::new(s);
        let mut line = String::new();
        from.read_line(&mut line).unwrap();
        let status = line[9..12].parse().unwrap();
        while line != "\r\n" {
            line.clear();
            from.read_line(&mut line).unwrap();
        }
        Stream { status, from }
    }

    fn get<T: View>(&self, path: &str) -> T {
        let (status, body) = self.ask(VIEWER, &format!("GET {path}"), "", b"");
        assert_eq!(status, 200, "{body}");
        from_json(body.as_bytes()).unwrap()
    }

    fn post(&self, token: &str, body: &str) -> (u16, String) {
        self.post_to(token, "/v1/runs", body)
    }

    fn post_to(&self, token: &str, path: &str, body: &str) -> (u16, String) {
        let head = format!(
            "content-type: application/json\r\ncontent-length: {}\r\n",
            body.len()
        );
        self.ask(token, &format!("POST {path}"), &head, body.as_bytes())
    }

    /// Starts a coordinated run and waits until its agent is at work.
    fn start_seated(&self, token: &str, plan: &str) -> String {
        let body = ask(&self.plan(plan), "mind the empty case").replace("false", "true");
        let (status, body) = self.post(token, &body);
        assert_eq!(status, 202, "{body}");
        let s: RunStatus = from_json(body.as_bytes()).unwrap();
        assert!(s.seat);
        let id = Digest(s.summary.id.0).to_string();
        let since = Instant::now();
        loop {
            let s: RunStatus = self.get(&format!("/v1/runs/{id}"));
            assert!(s.seat);
            if s.agents.iter().any(|a| a.entries > 1) {
                assert_eq!(s.summary.state, RunState::Running);
                assert_eq!((s.agents.len(), s.agents[0].name.as_str()), (1, "packet-a"));
                return id;
            }
            assert!(since.elapsed() < Duration::from_secs(60), "{s:?}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn seat(&self, who: &str, id: &str, act: &str) -> (u16, String) {
        self.post_to(who, &format!("/v1/runs/{id}/seat"), act)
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
    pub(super) fn stop(mut self) {
        let pid = self.child.id().to_string();
        assert!(Command::new("kill").arg(&pid).status().unwrap().success());
        assert!(self.child.wait().unwrap().success());
    }
}

/// A run's events as they come over the socket, in chunks of HTTP/1.1.
struct Stream {
    status: u16,
    from: BufReader<TcpStream>,
}

impl Stream {
    /// The next event as it was sent; `None` once the stream has ended, and
    /// ended as it should.
    fn next(&mut self) -> Option<String> {
        let mut line = String::new();
        self.from.read_line(&mut line).unwrap();
        let long = usize::from_str_radix(line.trim_end(), 16).unwrap();
        let mut chunk = vec![0; long + 2];
        self.from.read_exact(&mut chunk).unwrap();
        assert!(chunk.ends_with(b"\r\n"));
        chunk.truncate(long);
        (long > 0).then(|| String::from_utf8(chunk).unwrap())
    }

    /// The events up to the first that holds `word`, which is the last.
    fn to(&mut self, word: &str) -> String {
        let mut all = String::new();
        loop {
            let e = self.next().unwrap_or_else(|| panic!("no {word}: {all}"));
            all += &e;
            if e.contains(word) {
                return all;
            }
        }
    }
}

/// The number of the last event in `events`.
fn last_id(events: &str) -> &str {
    let last = events.rsplit("id: ").next().unwrap();
    last.lines().next().unwrap()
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
        no(400, "body", None)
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
    // A viewer can follow a plain run's journal while the model stalls.
    // Only a closed run can be replayed.
    let mut stream = s.follow(VIEWER, &long[0], None);
    assert_eq!(stream.status, 200);
    let seen = stream.to(r#""entry":"open""#);
    assert!(seen.contains(r#""kind":"loop_entry""#), "{seen}");
    assert!(!seen.contains(r#""kind":"end""#), "{seen}");
    drop(stream);
    let got = refused(s.ask(ANN, &format!("POST /v1/runs/{}/replay", long[0]), "", b""));
    assert_eq!(got, (409, "not_closed".into(), None));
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
    assert!(bad(first).contains("the template is of version 1"));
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

    // At every length of the coordinator's chain, whole entries or not, what
    // is shown of the run is the start of what is shown once it has closed.
    let whole = om_ares::record::events_of(out).unwrap();
    let copy = home.dir.path().join("grows");
    copy_tree(out, &copy);
    let chain = copy.join("coord/coord.log");
    let bytes = std::fs::read(&chain).unwrap();
    let mut lengths = std::collections::BTreeSet::new();
    for upto in (0..=bytes.len()).step_by(37).chain([bytes.len()]) {
        std::fs::write(&chain, &bytes[..upto]).unwrap();
        let shown = om_ares::record::so_far(&copy).unwrap();
        let shown = shown.map_or(Vec::new(), |(events, _)| events);
        assert_eq!(shown, whole[..shown.len()], "{upto}");
        assert!(shown.len() < whole.len(), "the end is the closed run's");
        lengths.insert(shown.len());
    }
    assert!(lengths.len() > 5, "{lengths:?}");
}

fn receipt(got: (u16, String)) -> SeatReceipt {
    assert_eq!(got.0, 200, "{}", got.1);
    from_json(got.1.as_bytes()).unwrap()
}

/// `om-loop dispatch verify` on the run of a coordinated plan.
pub(super) fn verified(run: &Path) -> String {
    let o = Command::new(recorder_path())
        .args(["dispatch", "verify"])
        .arg(run)
        .output()
        .unwrap();
    assert!(o.status.success(), "{o:?}");
    String::from_utf8(o.stdout).unwrap()
}

const NUDGE: &str = r#"{"kind":"nudge","agent":"packet-a","text":"check the empty input first"}"#;

/// A coordinated run started and steered from the app: who may, what is
/// refused and leaves nothing, and that what the receipts name is what the
/// coordinator wrote and the agent was sent.
#[test]
fn a_person_starts_a_coordinated_run_and_steers_it_from_the_app() {
    let shell = |id: &str, script: &str| {
        let args = serde_json::json!({ "script": script });
        format!("call\t{id}\tshell\t{args}")
    };
    let propose = serde_json::json!({"approach": "edit a()", "why": "a person asked"});
    let lines = vec![
        shell("c1", "echo one"),
        // The acts are made and taken while this reply is waited for.
        "slow\t8000".to_string(),
        shell("c2", "echo two"),
        format!("call\tp1\tpropose\t{propose}"),
        shell("c3", A_SCRIPT),
        "finish-call".to_string(),
    ];
    let peer = RoutedPeer::start(&[(ALPHA, lines)]);
    let plain = Peer::start(&["stall\t600000"]);
    let home = Home::new("app-seat");
    home.coordinated("pair.txt", &peer, 120)
        .plan("small.txt", &plain, 600, &[]);
    let s = home.serve();
    let rows = s.get::<EdgeInfo>("/v1/edge").plans;
    let rows: Vec<_> = rows.iter().map(|p| (p.name.as_str(), p.seat)).collect();
    assert_eq!(rows, [("pair", true), ("small", false)]);
    // Whoever starts it says that they know of its seat.
    let got = refused(s.post(ANN, &ask(&s.plan("pair"), "x")));
    assert_eq!(got, (400, "body".into(), None));

    let small = s.start(BOB, "small");
    let id = s.start_seated(ANN, "pair");
    let no = |who: &str, id: &str, act: &str| {
        let (status, code, hole) = refused(s.seat(who, id, act));
        assert_eq!(hole, None);
        (status, code)
    };
    assert_eq!(no(VIEWER, &id, NUDGE).0, 403);
    assert_eq!(
        no("a-token-nobody-was-ever-given-0123456789", &id, NUDGE).0,
        401
    );
    assert_eq!(no(BOB, &id, NUDGE), (403, "not_your_run".into()));
    assert_eq!(no(BOB, &small, NUDGE), (409, "seat_off".into()));
    assert_eq!(no(ANN, &"0".repeat(64), NUDGE).0, 404);
    for bad in [
        "",
        "{}",
        r#"{"kind":"nudge","agent":"packet-a"}"#,
        r#"{"kind":"nudge","agent":"packet-a","text":""}"#,
        r#"{"kind":"cancel","agent":"packet-a","as":"olga"}"#,
        r#"{"kind":"cancel","agent":"../packet-a"}"#,
        r#"{"kind":"start","agent":"packet-a"}"#,
        &NUDGE.replace("check", &"x".repeat(17 * 1024)),
    ] {
        assert_eq!(no(ANN, &id, bad), (400, "body".into()), "{bad}");
    }
    let other = NUDGE.replace("packet-a", "packet-b");
    assert_eq!(no(ANN, &id, &other), (404, "no_such_agent".into()));
    // Nothing of all that is an act.
    assert_eq!(home.acts().seated(), []);

    let nudged = receipt(s.seat(ANN, &id, NUDGE));
    let order =
        |nudge: &Digest| format!(r#"{{"kind":"order","agent":"packet-a","nudge":"{nudge}"}}"#);
    // An order that cites no nudge is taken in and refused, and the run goes on.
    let got = no(ANN, &id, &order(&Digest([3; 32])));
    assert_eq!(got, (409, "seat_refused".into()));
    let ordered = receipt(s.seat(OLGA, &id, &order(&nudged.message)));
    let answer = format!(
        r#"{{"kind":"answer","agent":"packet-a","proposal":"{}","verdict":{{"kind":"approve"}}}}"#,
        Digest([4; 32])
    );
    assert_eq!(no(ANN, &id, &answer), (409, "seat_refused".into()));
    assert_eq!(s.state(&id), RunState::Running);

    let state = s.over(&id);
    let RunState::Closed { head, outcome } = &state else {
        panic!("{state:?}")
    };
    assert_eq!(outcome, "coordinated");
    assert_eq!(no(ANN, &id, NUDGE), (409, "not_under_way".into()));

    // The coordinator's own chain says the same, act by act.
    let run = home.run(&id);
    let log = CoordLog::read_verified(&run.join("coord/coord.log"), Digest32(head.0)).unwrap();
    let place = |d: &Digest| {
        let at = log.entries().iter().position(|e| e.digest().0 == d.0);
        at.expect("the entry of the receipt")
    };
    for (r, body) in [(&nudged, 0x11), (&ordered, 0x12)] {
        let at = place(&r.coord_entry);
        let next = &log.entries()[at + 1].body().kind;
        let sent = matches!(next, CoordKind::Sent { message, body: b, .. }
            if message.0 == r.message.0 && *b == body);
        assert!(sent, "{next:?}");
    }
    let refusals: Vec<_> = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            CoordKind::SeatRefused { seq, why, .. } => Some((*seq, *why)),
            _ => None,
        })
        .collect();
    let want = [(2, SeatRefusal::NoNudge), (4, SeatRefusal::NotTheAnswerer)];
    assert_eq!(refusals, want);
    assert!(verified(&run).contains("sent"));
    // The words reached the agent: the person's nudge and their task.
    let requests: String = std::fs::read_dir(run.join("slices/packet-a/run/transcript"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.to_string_lossy().ends_with("-request.json"))
        .map(|p| std::fs::read_to_string(p).unwrap())
        .collect();
    for words in [
        "Nudge from a person on the run's seat",
        "check the empty input first",
        "The person who started this run asks:",
        "mind the empty case",
    ] {
        assert!(requests.contains(words), "{words}");
    }
    // It is shown and replayed like any other coordinated run.
    let (code, events) = s.ask(VIEWER, &format!("GET /v1/runs/{id}/events"), "", b"");
    assert_eq!(code, 200, "{events}");
    for word in ["\"kind\":\"seat_act\"", "seat_refused", "\"kind\":\"end\""] {
        assert!(events.contains(word), "{word}");
    }
    let view: ReceiptView = s.get(&format!("/v1/receipts/{}", nudged.coord_entry));
    assert_eq!((view.log, view.head), (LogName::Coord, *head));
    let (code, body) = s.ask(ANN, &format!("POST /v1/runs/{id}/replay"), "", b"");
    assert_eq!(code, 200, "{body}");
    let verdict: ReplayVerdict = from_json(body.as_bytes()).unwrap();
    let failed = verdict.legs.iter().any(|l| l.verdict == LegVerdict::Fail);
    assert!(!failed, "{verdict:?}");
    s.stop();

    // Who asked, in the edge's own log; the refused ones too.
    let acts = home.acts();
    let who: Vec<_> = acts
        .seated()
        .iter()
        .map(|a| (a.name.as_str(), a.number, a.seq))
        .collect();
    let first = nudged.edge_seq;
    assert_eq!(ordered.edge_seq, first + 2);
    let want = [ANN, ANN, OLGA, ANN]
        .iter()
        .enumerate()
        .map(|(i, name)| (*name, i as u32 + 1, first + i as u64));
    assert_eq!(who, want.collect::<Vec<_>>());
    let in_chain: Vec<_> = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            CoordKind::Seat { act, .. } | CoordKind::SeatRefused { act, .. } => Some(act.0),
            _ => None,
        })
        .collect();
    let logged: Vec<_> = acts.seated().iter().map(|a| a.act.0).collect();
    assert_eq!(logged, in_chain);
}

/// A person follows a run as it goes on, reads in its status what its agent
/// asks, answers that, and sees what came of it: the events are the ones the
/// closed run has, however often the stream was lost.
#[test]
fn a_person_follows_a_run_and_answers_what_its_agent_asks() {
    let shell = |id: &str, script: &str| {
        let args = serde_json::json!({ "script": script });
        format!("call\t{id}\tshell\t{args}")
    };
    let propose = serde_json::json!({"approach": "edit a() by hand", "why": "the module is new"});
    let lines = vec![
        shell("c1", "echo one"),
        "slow\t3000".to_string(),
        shell("c2", "echo two"),
        format!("call\tp1\tpropose\t{propose}"),
        shell("c3", A_SCRIPT),
        "finish-call".to_string(),
    ];
    let mut waits = vec![shell("c1", "echo one")];
    waits.extend(vec!["stall\t600000".to_string(); 4]);
    let (peer, stalls) = (
        RoutedPeer::start(&[(ALPHA, lines)]),
        RoutedPeer::start(&[(ALPHA, waits)]),
    );
    let home = Home::new("app-follow");
    let answered = [
        ("answerer rule", "answerer seat"),
        ("wait-ms 0", "wait-ms 60000"),
    ];
    home.coordinated_with("pair.txt", &peer, 120, &answered)
        .coordinated("long.txt", &stalls, 600);
    let s = home.serve();
    let id = s.start_seated(ANN, "pair");
    let at = format!("/v1/runs/{id}");
    let status = || s.get::<RunStatus>(&at);

    let mut stream = s.follow(VIEWER, &id, None);
    assert_eq!(stream.status, 200);
    let mut seen = stream.to(r#""kind":"loop_entry""#);
    assert!(status().proposals.is_empty() && status().nudges.is_empty());
    let nudged = receipt(s.seat(ANN, &id, NUDGE));
    let nudges = status().nudges;
    let [nudge] = &nudges[..] else {
        panic!("{nudges:?}")
    };
    assert_eq!(nudge.nudge, nudged.message);
    assert!(nudge.agent == "packet-a" && nudge.text.contains("check the empty input first"));
    // Ordered to think again, the agent proposes, and waits for the answer.
    let order = format!(
        r#"{{"kind":"order","agent":"packet-a","nudge":"{}"}}"#,
        nudge.nudge
    );
    receipt(s.seat(ANN, &id, &order));
    seen += &stream.to(r#""entry":"took""#);
    assert!(!seen.contains(r#""kind":"end""#));
    // What stands in the run's own log is what was sent, and no less.
    let log = std::fs::read(home.run(&id).join("edge/events.log")).unwrap();
    let held = om_ares::events::verify(&log).unwrap();
    assert!(held.end.is_none() && held.events.len() as u64 > last_id(&seen).parse().unwrap());
    let now = status();
    assert_eq!(now.summary.state, RunState::Running);
    assert!(now.events_head >= last_id(&seen).parse().unwrap());
    let [open] = &now.proposals[..] else {
        panic!("{now:?}")
    };
    let words = (&*open.agent, &*open.why, &*open.approach, &open.ask);
    let want = ("packet-a", "the module is new", "edit a() by hand", &None);
    assert_eq!(words, want);
    // The stream is lost, and nothing of the run with it.
    drop(stream);
    let past = (now.events_head + 1000).to_string();
    assert_eq!(s.follow(VIEWER, &id, Some(&past)).status, 400);
    let mut stream = s.follow(BOB, &id, Some(last_id(&seen)));

    let answer = format!(
        r#"{{"kind":"answer","agent":"packet-a","proposal":"{}","verdict":{{"kind":"amend","text":"keep the old name"}}}}"#,
        open.proposal
    );
    assert_eq!(refused(s.seat(BOB, &id, &answer)).0, 403);
    receipt(s.seat(ANN, &id, &answer));
    assert_eq!(status().proposals, []);
    // The same answer names a proposal that is no longer open.
    let (code, word, _) = refused(s.seat(ANN, &id, &answer));
    assert!([(409, "seat_refused"), (409, "not_under_way")].contains(&(code, &*word)));

    seen += &stream.to(r#""kind":"end""#);
    assert_eq!(stream.next(), None);
    // Whoever has read the end finds the run closed.
    let now = status();
    assert!(matches!(now.summary.state, RunState::Closed { .. }));
    assert!(now.nudges.is_empty() && !now.seat);
    assert_eq!(now.events_head.to_string(), last_id(&seen));
    let mut stream = s.follow(OLGA, &id, None);
    assert_eq!(stream.to(r#""kind":"end""#), seen);
    let requests: String = std::fs::read_dir(home.run(&id).join("slices/packet-a/run/transcript"))
        .unwrap()
        .map(|e| std::fs::read_to_string(e.unwrap().path()).unwrap_or_default())
        .collect();
    assert!(requests.contains("keep the old name"));
    assert!(verified(&home.run(&id)).contains("sent"));

    // The edge stops: the stream ends, without an end, and the next edge has
    // the rest of the same events.
    let id = s.start_seated(ANN, "long");
    let mut stream = s.follow(VIEWER, &id, None);
    let mut seen = stream.to(r#""kind":"loop_entry""#);
    let since = Instant::now();
    std::thread::scope(|t| {
        t.spawn(|| s.stop());
        while let Some(e) = stream.next() {
            seen += &e;
        }
    });
    assert!(since.elapsed() < Duration::from_secs(30));
    assert!(!seen.contains(r#""kind":"end""#));
    let s = home.serve();
    assert!(matches!(s.state(&id), RunState::Closed { .. }));
    let whole = s.follow(VIEWER, &id, None).to(r#""kind":"end""#);
    let rest = s
        .follow(VIEWER, &id, Some(last_id(&seen)))
        .to(r#""kind":"end""#);
    assert_eq!(seen + &rest, whole);
}

/// A person cancels one, its wall ends one and the edge's stop one: each has
/// its record, whole.
#[test]
fn a_coordinated_run_that_is_ended_closes_its_record() {
    let mut lines = vec![
        "slow\t2000".to_string(),
        "call\tc1\tshell\t{\"script\":\"echo one\"}".to_string(),
    ];
    lines.extend(vec!["stall\t600000".to_string(); 4]);
    let peer = RoutedPeer::start(&[(ALPHA, lines)]);
    let home = Home::new("app-seat-ends");
    home.coordinated("short.txt", &peer, 6)
        .coordinated("long.txt", &peer, 600);
    // By itself, the program says with its status that nothing was merged.
    let dir = home.dir.path();
    write(dir, "task.txt", "do it");
    write(dir, "cancel", "");
    let o = Command::new(recorder_path())
        .args(["template", "run", "plans/long.txt", "--out", "alone"])
        .args(["--cancel-file", "cancel", "task.txt"])
        .current_dir(dir)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&o.stderr);
    assert!(
        o.status.code() == Some(3) && said.contains("did not merge"),
        "{o:?}"
    );
    verified(&dir.join("alone"));
    let s = home.serve();
    let cancelled = s.start_seated(ANN, "long");
    let cancel = r#"{"kind":"cancel","agent":"packet-a"}"#;
    receipt(s.seat(OLGA, &cancelled, cancel));
    let state = s.over(&cancelled);
    assert!(matches!(state, RunState::Closed { .. }), "{state:?}");

    let wall = s.start_seated(ANN, "short");
    let long = s.start_seated(BOB, "long");
    let state = s.over(&wall);
    assert!(matches!(state, RunState::Closed { .. }), "{state:?}");
    assert_eq!(s.state(&long), RunState::Running);
    s.stop();
    let ends: Vec<_> = home.acts().started().iter().map(|s| s.ended).collect();
    let closed = |e: &Option<How>| matches!(e, Some(How::Closed { .. }));
    assert!(ends.len() == 3 && ends.iter().all(closed), "{ends:?}");
    let s = home.serve();
    for (id, said) in [
        (&cancelled, "failed"),
        (&wall, "stopped"),
        (&long, "stopped"),
    ] {
        let state = s.state(id);
        assert!(matches!(state, RunState::Closed { .. }), "{state:?}");
        let v = verified(&home.run(id));
        assert!(v.contains(&format!("slice packet-a: {said}\n")), "{v}");
        let (code, events) = s.ask(VIEWER, &format!("GET /v1/runs/{id}/events"), "", b"");
        assert!(
            code == 200 && events.contains("\"kind\":\"end\""),
            "{events}"
        );
    }
}

/// `om-loop template check` passes no plan whose every run would be refused
/// by the plan and this machine alone, and none that hands its run what
/// `--keep-out` closes.
#[test]
fn a_plan_that_no_run_could_be_made_of_is_refused_before_it_is_served() {
    let peer = Peer::start(&[]);
    let home = Home::new("app-check");
    let dir = home.dir.path();
    let check = |args: &[&str], keep: &[&Path]| {
        let mut text = "om-loop dispatch template v2\nwall-seconds 60\n".to_string();
        for a in args {
            text += &format!("arg {a}\n");
        }
        write(dir, "one.txt", &text);
        let mut c = Command::new(recorder_path());
        c.args(["template", "check", "one.txt"]).current_dir(dir);
        for k in keep {
            c.arg("--keep-out").arg(k);
        }
        let o = c.output().unwrap();
        let out = String::from_utf8(o.stdout).unwrap();
        assert_eq!(o.status.success(), out.starts_with("template "), "{out}");
        (o.status.success(), String::from_utf8(o.stderr).unwrap())
    };
    let base = peer.base();
    let with = |endpoint: &str, more: &[&str]| -> Vec<String> {
        let mut all = vec!["--endpoint", endpoint, "--model", "peer-model"];
        all.extend(["--context-window", "8192", "--tokens-unlimited"]);
        all.extend(more);
        all.into_iter().map(String::from).collect()
    };
    let of = |endpoint: &str, more: &[&str], keep: &[&Path]| {
        let args = with(endpoint, more);
        check(&args.iter().map(String::as_str).collect::<Vec<_>>(), keep)
    };
    assert_eq!(of(&base, &[], &[]), (true, String::new()));
    let gone = dir.join("no-such-folder");
    let gone = gone.to_str().unwrap();
    for (endpoint, more, words) in [
        ("ftp://127.0.0.1/x", &[][..], "ftp"),
        ("nonsense", &[], "nonsense"),
        (&base, &["--shell-write", "/dev"], "/dev"),
        (&base, &["--shell-read", gone], "no-such-folder"),
        (
            &base,
            &[
                "--library",
                "http://example.com:1",
                "--library-collection",
                "c",
            ],
            "--library",
        ),
        (&base, &["--code"], "--workspace"),
    ] {
        let (passed, said) = of(endpoint, more, &[]);
        assert!(
            !passed && said.contains(words),
            "{endpoint} {more:?}: {said}"
        );
    }
    // A folder of a run's own passes, and what is closed to it does not,
    // whether it is that, holds it or lies in it, by whatever name.
    for d in ["mine", "kept/in"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
    }
    std::os::unix::fs::symlink("kept", dir.join("link")).unwrap();
    let kept = dir.join("kept");
    let path = |d: &str| dir.join(d).to_str().unwrap().to_string();
    for flag in ["--shell-read", "--shell-write"] {
        assert_eq!(
            of(&base, &[flag, &path("mine")], &[&kept]),
            (true, String::new())
        );
        for d in ["kept", "kept/in", "link", "link/in", "mine/../kept", ""] {
            let (passed, said) = of(&base, &[flag, &path(d)], &[gone.as_ref(), &kept]);
            assert!(!passed && said.contains("--keep-out"), "{flag} {d}: {said}");
        }
    }
    // What every command may read is closed to none of them. No jail on
    // macOS reads /proc, which is not there: a plan passes that closes it.
    let proc_is_read = !MAC;
    for (keep, read) in [
        ("/etc/om-ares/principals", true),
        ("/usr/share/x", true),
        ("/proc", proc_is_read),
        ("/", true),
    ] {
        let (passed, said) = of(&base, &[], &[keep.as_ref()]);
        assert_eq!(passed, !read, "{keep}: {said}");
        assert_eq!(
            said.contains("what every jail reads"),
            read,
            "{keep}: {said}"
        );
    }
    // The edge closes each of its own files and folders.
    let serve = |grant: &str| {
        home.plan("small.txt", &peer, 60, &["--shell-write", &path(grant)]);
        home.refused()
    };
    for grant in ["root", "plans", "principals", "logs", ""] {
        assert!(serve(grant).contains("--keep-out"), "{grant}");
    }
    home.plan("small.txt", &peer, 60, &["--shell-write", &path("mine")]);
    home.serve().stop();
    // So it does with the workspace of a coordinated plan.
    let routed = RoutedPeer::start(&[(ALPHA, vec![])]);
    home.coordinated("pair.txt", &routed, 60).serve().stop();
    let file = dir.join("plans/pair.txt");
    let text = std::fs::read_to_string(&file).unwrap();
    let line = format!("workspace {}\n", path("repo"));
    assert!(text.contains(&line));
    std::fs::write(
        &file,
        text.replace(&line, &format!("workspace {}\n", dir.display())),
    )
    .unwrap();
    assert!(home.refused().contains("the workspace"));
}

/// A run whose record is whole closed, though its events could not be written
/// down: the edge says why it does not show them, and the next one writes
/// them.
#[test]
fn a_closed_run_whose_events_could_not_be_written_is_filled_by_the_next_edge() {
    let peer = Peer::start(&["slow\t2000", "finish-call"]);
    let home = Home::new("app-unfilled");
    home.plan("small.txt", &peer, 60, &[]);
    let s = home.serve();
    let id = s.start(ANN, "small");
    s.until(&id, |s| *s == RunState::Running);
    // A file stands where the folder of the events is to be made.
    let stands = home.run(&id).join("edge");
    std::fs::write(&stands, "").unwrap();
    let since = Instant::now();
    while home.acts().started()[0].ended.is_none() {
        assert!(since.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(20));
    }
    let ended = home.acts().started()[0].ended;
    assert!(matches!(ended, Some(How::Closed { .. })), "{ended:?}");
    std::fs::remove_file(&stands).unwrap();
    let events = format!("GET /v1/runs/{id}/events");
    for line in [&events, &format!("GET /v1/runs/{id}")] {
        let got = s.ask(VIEWER, line, "", b"");
        assert!(got.1.contains("cannot read the events log"), "{got:?}");
        assert_eq!(refused(got).0, 409);
    }
    s.stop();
    // Another run's record in its place is not written to.
    let (run, away) = (home.run(&id), home.dir.path().join("away"));
    std::fs::rename(&run, &away).unwrap();
    let from = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/harness");
    copy_tree(&from.join("three-step"), &run);
    let s = home.serve();
    assert!(
        s.said.iter().any(|l| l.contains("another run")),
        "{:?}",
        s.said
    );
    assert!(!run.join("edge").exists());
    s.stop();
    std::fs::remove_dir_all(&run).unwrap();
    std::fs::rename(&away, &run).unwrap();
    let s = home.serve();
    let filled = |l: &String| l.contains(&id) && l.contains("was not finished");
    assert!(s.said.iter().any(filled), "{:?}", s.said);
    let state = s.state(&id);
    assert!(matches!(state, RunState::Closed { .. }), "{state:?}");
    let (code, body) = s.ask(VIEWER, &events, "", b"");
    assert!(code == 200 && body.contains("\"kind\":\"end\""), "{body}");
}
