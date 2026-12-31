//! `om-ares serve` as the program it is, over its socket: every role on
//! every route, what is refused before the gate, and what is shown of runs
//! that verify and runs that do not. The runs are committed ones.
//!
//! Provenance: written in this repository (packet EDGE-2, 2026-12-25).
#![cfg(unix)]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use om_ares::acts::Acts;
use om_ares::app::{PAGE_POLICY, POLICY};
use om_ares::events::verify;
use om_ares::record::EVENTS_LOG;
use om_ares::view::{
    from_json, to_json, Digest, EdgeError, EdgeInfo, FactsSheet, LegVerdict, LogName, ReceiptView,
    ReplayVerdict, RunList, RunState, RunStatus, View,
};
use om_ares::{RouteClass, ROUTES};
use om_gate::{CredentialDigest, FILE_HEADER};

const VIEWER: &str = "a-viewer-of-the-app-edge-0123456789abcd";
const OPERATOR: &str = "an-operator-of-the-app-edge-0123456789ab";
/// Another operator, who added none of the runs.
const OTHER: &str = "another-operator-of-the-app-edge-0123456";
const OWNER: &str = "an-owner-of-the-app-edge-0123456789abcde";
/// Two runs answered by real models, one of which its server ended.
const RUNS: [(&str, &str); 2] = [
    ("three-step", "evidence/m1/harness/three-step"),
    ("beam-T1", "evidence/review/relay-live/records/beam-T1/run"),
];
const OUTCOMES: [&str; 2] = ["finished", "model_failed_bad_request"];

struct Home(PathBuf);

impl Home {
    fn new(tag: &str) -> Home {
        let d = std::env::temp_dir().join(format!("om-ares-serve-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("root/runs")).unwrap();
        let mut text = format!("{FILE_HEADER}\n");
        for (role, name, token) in [
            ("operator", "ann", OPERATOR),
            ("operator", "bob", OTHER),
            ("owner", "olga", OWNER),
            ("viewer", "vic", VIEWER),
        ] {
            let digest = CredentialDigest::of(token.as_bytes()).digest();
            text += &format!("{role} {name} {digest}\n");
        }
        let file = d.join("principals");
        std::fs::write(&file, text).unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        Home(d)
    }

    fn run(&self, folder: &str) -> PathBuf {
        self.0.join("root/runs").join(folder)
    }

    /// The folder of a committed run, put in the root.
    fn put(&self, folder: &str, from: &str) {
        let from = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(from);
        std::fs::create_dir_all(self.run(folder).join("store")).unwrap();
        for f in ["loop.log", "loop.head", "plan.bin"] {
            std::fs::copy(from.join(f), self.run(folder).join(f)).unwrap();
        }
        for f in std::fs::read_dir(from.join("store")).unwrap() {
            let f = f.unwrap();
            let to = self.run(folder).join("store").join(f.file_name());
            std::fs::copy(f.path(), to).unwrap();
        }
    }

    fn add(&self, who: &str, folder: &str) -> (Option<i32>, String) {
        self.om_ares(&[
            "runs",
            "add",
            "--root",
            "root",
            "--principals",
            "principals",
            "--as",
            who,
            folder,
        ])
    }

    /// Runs a command that is to end by itself, and stops it when it does not.
    fn om_ares(&self, args: &[&str]) -> (Option<i32>, String) {
        let mut child = Command::new(env!("CARGO_BIN_EXE_om-ares"))
            .args(args)
            .current_dir(&self.0)
            .stdout(Stdio::piped())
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
        let said = [o.stdout, o.stderr].concat();
        (o.status.code(), String::from_utf8(said).unwrap())
    }

    /// With both runs added.
    fn full(tag: &str) -> Home {
        let home = Home::new(tag);
        for (folder, from) in RUNS {
            home.put(folder, from);
            let (code, said) = home.add("ann", folder);
            assert_eq!(code, Some(0), "{said}");
        }
        home
    }

    /// The acts, read from a copy: a process that another test starts may
    /// hold for a moment what is open here, and with it the log's lock.
    fn acts(&self) -> Acts {
        let copy = self.0.join("edge-copy.log");
        std::fs::copy(self.0.join("root/edge.log"), &copy).unwrap();
        Acts::open(&copy).unwrap()
    }

    fn serve(&self, more: &[&str]) -> Served {
        let mut args = vec![
            "serve",
            "--listen",
            "127.0.0.1:0",
            "--root",
            "root",
            "--principals",
            "principals",
            "--auth-log",
            "auth.log",
        ];
        args.extend(more);
        let mut child = Command::new(env!("CARGO_BIN_EXE_om-ares"))
            .args(&args)
            .current_dir(&self.0)
            .stderr(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut said = Vec::new();
        let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let at = loop {
            let line = lines.next().unwrap_or_else(|| panic!("{said:?}")).unwrap();
            said.push(line.clone());
            if let Some((_, rest)) = line.split_once("listening on http://") {
                break rest.split(' ').next().unwrap().to_string();
            }
        };
        Served {
            child,
            at,
            said: said.join("\n"),
        }
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Served {
    child: Child,
    at: String,
    /// What it said on stderr up to the listening line.
    said: String,
}

struct Got {
    status: u16,
    head: String,
    body: Vec<u8>,
}

impl Got {
    fn view<T: View>(&self) -> T {
        let text = String::from_utf8_lossy(&self.body);
        from_json(&self.body).unwrap_or_else(|e| panic!("{e}: {} {text}", self.status))
    }
    fn code(&self) -> String {
        let e: EdgeError = self.view();
        assert_eq!(e.status, self.status);
        e.code
    }
    fn field(&self, name: &str) -> Option<&str> {
        self.head.lines().find_map(|l| {
            let (n, v) = l.split_once(": ")?;
            n.eq_ignore_ascii_case(name).then_some(v)
        })
    }
}

impl Served {
    /// One request on a connection of its own, its fields as given.
    fn raw(&self, line: &str, fields: &str) -> Got {
        self.sent(line, &format!("{fields}connection: close\r\n"))
    }

    /// The same, for an answer after which the server closes by itself.
    fn sent(&self, line: &str, fields: &str) -> Got {
        let mut s = TcpStream::connect(&self.at).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        write!(s, "{line} HTTP/1.1\r\n{fields}\r\n").unwrap();
        let mut all = Vec::new();
        s.read_to_end(&mut all).unwrap();
        let end = all.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = String::from_utf8(all[..end].to_vec()).unwrap();
        let mut body = all[end + 4..].to_vec();
        if head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            body = unchunked(&body);
        }
        Got {
            status: head[9..12].parse().unwrap(),
            head,
            body,
        }
    }

    fn ask(&self, token: Option<&str>, line: &str, more: &str) -> Got {
        let auth = token.map_or(String::new(), |t| format!("authorization: Bearer {t}\r\n"));
        self.raw(line, &format!("host: {}\r\n{auth}{more}", self.at))
    }

    fn get(&self, path: &str) -> Got {
        self.ask(Some(VIEWER), &format!("GET {path}"), "")
    }

    /// Stops it as a process manager does.
    fn stop(mut self) -> String {
        let pid = self.child.id().to_string();
        assert!(Command::new("kill").arg(&pid).status().unwrap().success());
        let code = self.child.wait().unwrap();
        let mut said = String::new();
        let mut out = self.child.stdout.take().unwrap();
        out.read_to_string(&mut said).unwrap();
        assert!(code.success(), "{code:?} {said}");
        said
    }
}

impl Drop for Served {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn unchunked(mut b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let eol = b.windows(2).position(|w| w == b"\r\n").unwrap();
        let n = usize::from_str_radix(std::str::from_utf8(&b[..eol]).unwrap(), 16).unwrap();
        if n == 0 {
            return out;
        }
        out.extend(&b[eol + 2..eol + 2 + n]);
        b = &b[eol + 2 + n + 2..];
    }
}

fn ids(s: &Served) -> Vec<String> {
    let l: RunList = s.get("/v1/runs").view();
    l.runs.iter().map(|r| Digest(r.id.0).to_string()).collect()
}

/// G-EDGE-1: each role on each route of the table, and with no token and a
/// wrong one.
#[test]
fn every_role_on_every_route() {
    let home = Home::full("roles");
    let s = home.serve(&[]);
    let id = ids(&s)[0].clone();
    let status: RunStatus = s.get(&format!("/v1/runs/{id}")).view();
    let entry = status.agents[0].chain_head.to_string();
    for (method, pattern, class) in ROUTES {
        let path = pattern.replace("{run}", &id).replace("{digest}", &entry);
        let path = path.replace("{file}", "main.js");
        let line = format!("{} {path}", method.word().to_uppercase());
        // What a role that may is answered: no facts file and no plans were
        // given, and a request with no body is none for a seat.
        let served = match (class, *pattern) {
            (_, "/v1/runs/{run}/replay") => 200,
            (_, "/v1/facts" | "/v1/runs")
                if *class == RouteClass::Act || *pattern == "/v1/facts" =>
            {
                404
            }
            (_, "/v1/runs/{run}/seat") => 415,
            (_, "/" | "/app/{file}") => 404,
            _ => 200,
        };
        let viewer = if *class == RouteClass::Act {
            403
        } else {
            served
        };
        for (who, want) in [
            (Some(VIEWER), viewer),
            (Some(OPERATOR), served),
            (Some(OWNER), served),
        ] {
            let got = s.ask(who, &line, "");
            assert_eq!(got.status, want, "{line} {who:?}");
            assert_eq!(got.field("x-content-type-options"), Some("nosniff"));
            assert!(got.field("cache-control").unwrap().starts_with("no-store"));
            assert!(got.field("x-om-auth-seq").is_some(), "{line}: not recorded");
            assert_eq!(got.field("content-security-policy"), Some(POLICY));
            assert_eq!(
                got.field("cross-origin-resource-policy"),
                Some("same-origin")
            );
            if want == 404 {
                let e: EdgeError = got.view();
                let want = match *class {
                    RouteClass::Act => ("no_plans", None),
                    RouteClass::Public => ("no_app", None),
                    _ => ("no_facts", Some("H-FACTS-01")),
                };
                assert_eq!((e.code.as_str(), e.hole.as_deref()), want);
            }
        }
        for who in [None, Some("a-token-nobody-was-ever-given-0123456789")] {
            let got = s.ask(who, &line, "");
            if *class == RouteClass::Public {
                let empty = *pattern == "/healthz";
                assert_eq!((got.status, got.body.is_empty()), (served, empty));
                continue;
            }
            assert_eq!(
                (got.status, got.code()),
                (401, "unauthenticated".into()),
                "{line}"
            );
            let asks = got.field("www-authenticate").unwrap();
            assert!(asks.starts_with(r#"Bearer realm="om-ares""#), "{asks}");
        }
    }
    // What the table does not hold: 404 to who may ask, and nothing to the rest.
    for (who, want) in [(Some(OWNER), 404), (Some(VIEWER), 403), (None, 401)] {
        assert_eq!(s.ask(who, "GET /v1/nothing", "").status, want);
    }
    // A body no route reads: the answer says that the connection ends, before
    // a byte of it was sent.
    let auth = format!("host: {}\r\nauthorization: Bearer {OWNER}\r\n", s.at);
    let got = s.sent("POST /v1/runs", &format!("{auth}content-length: 5\r\n"));
    assert_eq!((got.status, got.field("connection")), (404, Some("close")));
    let line = format!("POST /v1/runs/{id}/replay");
    let got = s.sent(&line, &format!("{auth}content-length: 5\r\n"));
    assert_eq!((got.status, got.field("connection")), (400, Some("close")));
    assert_eq!(got.code(), "body");
    let other = s.ask(Some(OWNER), "DELETE /v1/runs", "");
    assert_eq!(
        (other.status, other.field("allow")),
        (405, Some("GET, HEAD, POST"))
    );
}

#[test]
fn what_is_refused_before_the_gate_costs_it_no_frame_and_is_not_repeated() {
    let home = Home::full("before");
    let s = home.serve(&[]);
    let secret = "a-secret-in-the-wrong-place";
    let host = format!("host: {}\r\n", s.at);
    let good = format!("{host}authorization: Bearer {OWNER}\r\n");
    let before = s
        .get("/v1/edge")
        .field("x-om-auth-seq")
        .unwrap()
        .to_string();
    for (line, fields, want) in [
        (
            format!("GET /v1/runs?access_token={secret}"),
            good.clone(),
            400,
        ),
        (format!("GET /v1/edge?{secret}"), good.clone(), 400),
        (format!("GET /healthz?{secret}"), host.clone(), 400),
        ("GET /v1/runs?limit=0".into(), good.clone(), 400),
        (
            "GET /v1/runs".into(),
            good.replace(&s.at, "evil.example"),
            421,
        ),
        (
            "GET /v1/runs".into(),
            format!("{good}origin: https://evil.example\r\n"),
            403,
        ),
        (
            "GET /v1/runs".into(),
            format!("{good}sec-fetch-site: cross-site\r\n"),
            403,
        ),
        (
            "POST /v1/runs".into(),
            format!("{good}transfer-encoding: gzip, chunked\r\n"),
            501,
        ),
    ] {
        let got = s.raw(&line, &fields);
        assert_eq!(got.status, want, "{line} {fields}");
        assert!(got.field("x-om-auth-seq").is_none());
        let text = String::from_utf8_lossy(&got.body).to_string();
        assert!(!text.contains(secret), "{text}");
        got.code();
    }
    let after = s
        .get("/v1/edge")
        .field("x-om-auth-seq")
        .unwrap()
        .to_string();
    let n = |t: &str| t.parse::<u64>().unwrap();
    assert_eq!(n(&after), n(&before) + 1);
    let said = s.stop();
    assert!(
        said.contains(&format!("{} decisions", n(&after) + 1)),
        "{said}"
    );
    let log = std::fs::read(home.0.join("auth.log")).unwrap();
    let there = |what: &str| log.windows(what.len()).any(|w| w == what.as_bytes());
    assert!(!there(secret) && !there(OWNER) && !there(VIEWER) && there("vic"));
}

/// The page's own requests are served and no other page's; its files are the
/// ones its manifest names; and without `--app` no page is a client.
#[test]
fn the_page_is_a_client_and_no_other_page_is() {
    let home = Home::full("page");
    let dir = home.0.join("page");
    om_private::keep(&dir).unwrap();
    let digest = |b: &[u8]| {
        use sha2::Digest as _;
        Digest(sha2::Sha256::digest(b).into())
    };
    let put = |name: &str, bytes: &[u8]| {
        let file = dir.join(name);
        std::fs::write(&file, bytes).unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        format!("file {} {name}\n", digest(bytes))
    };
    let view = include_bytes!("../../../bindings/ares/view.ts");
    let (index, main) = (&b"<!doctype html>"[..], &b"export {};"[..]);
    let manifest = [
        format!("om-ares app v1\nview {}\n", digest(view)),
        put("index.html", index),
        put("main.js", main),
    ]
    .concat();
    put("notes.js", b"not in the manifest");
    put("MANIFEST", manifest.as_bytes());

    let s = home.serve(&["--app", "page"]);
    let name = digest(manifest.as_bytes());
    assert!(s.said.contains(&format!("page {name}")), "{}", s.said);
    let edge: EdgeInfo = s.get("/v1/edge").view();
    assert_eq!(edge.app, Some(name));
    for (path, media, bytes) in [
        ("/", "text/html; charset=utf-8", index),
        ("/app/index.html", "text/html; charset=utf-8", index),
        ("/app/main.js", "text/javascript; charset=utf-8", main),
    ] {
        let got = s.ask(None, &format!("GET {path}"), "");
        assert_eq!((got.status, &got.body[..]), (200, bytes), "{path}");
        for (name, value) in [
            ("content-type", media),
            ("content-security-policy", PAGE_POLICY),
            ("x-content-type-options", "nosniff"),
            ("cache-control", "no-store"),
            ("referrer-policy", "no-referrer"),
            ("cross-origin-opener-policy", "same-origin"),
            ("cross-origin-resource-policy", "same-origin"),
        ] {
            assert_eq!(got.field(name), Some(value), "{path}");
        }
        assert_eq!(got.head.matches("content-security-policy").count(), 1);
    }
    for path in ["notes.js", "MANIFEST", "%2e%2e", "main.js%00"] {
        let got = s.ask(None, &format!("GET /app/{path}"), "");
        assert_eq!((got.status, got.code()), (404, "no_such_file".into()));
    }
    // What it holds is what it read when it started.
    put("main.js", b"changed");
    let got = s.ask(None, "GET /app/main.js", "");
    assert_eq!(got.body, main);

    let same = format!("origin: http://{}\r\nsec-fetch-site: same-origin\r\n", s.at);
    let port = s.at.rsplit_once(':').unwrap().1;
    let ask = |s: &Served, more: &str| s.ask(Some(VIEWER), "GET /v1/edge", more).status;
    assert_eq!(ask(&s, &same), 200);
    // Being the page is no credential.
    assert_eq!(s.ask(None, "GET /v1/edge", &same).status, 401);
    for other in [
        format!("origin: http://localhost:{port}\r\n"),
        format!("origin: https://{}\r\n", s.at),
        "origin: null\r\n".into(),
        same.replace("same-origin", "same-site"),
        same.replace("same-origin", "none"),
        format!("{same}origin: http://{}\r\n", s.at),
    ] {
        assert_eq!(ask(&s, &other), 403, "{other}");
    }
    // A name pointed here, whose page would agree with itself.
    let rebound = format!(
        "host: evil.example:{port}\r\norigin: http://evil.example:{port}\r\nauthorization: Bearer {VIEWER}\r\n"
    );
    assert_eq!(s.raw("GET /v1/edge", &rebound).status, 421);
    s.stop();

    // It does not start on the changed file, and leaves no log of that start.
    let args = [
        "serve",
        "--listen",
        "127.0.0.1:0",
        "--root",
        "root",
        "--principals",
        "principals",
        "--auth-log",
        "b.log",
        "--app",
        "page",
    ];
    let (code, said) = home.om_ares(&args);
    assert_eq!(code, Some(1), "{said}");
    assert!(said.contains("not the one in its manifest"), "{said}");
    assert!(!home.0.join("b.log").exists());

    std::fs::remove_file(home.0.join("auth.log")).unwrap();
    let _ = std::fs::remove_file(home.0.join("auth.log.head"));
    let s = home.serve(&[]);
    assert!(s.said.contains("no page"), "{}", s.said);
    let same = format!("origin: http://{}\r\nsec-fetch-site: same-origin\r\n", s.at);
    assert_eq!((ask(&s, ""), ask(&s, &same)), (200, 403));
}

#[test]
fn the_runs_are_listed_in_the_order_they_were_added_page_by_page() {
    let home = Home::full("list");
    let s = home.serve(&[]);
    let all: RunList = s.get("/v1/runs").view();
    assert_eq!((all.runs.len(), all.next), (2, None));
    for (i, r) in all.runs.iter().enumerate() {
        assert_eq!((r.started_seq, r.started_by.as_str()), (i as u64, "ann"));
        let head = std::fs::read_to_string(home.run(RUNS[i].0).join("loop.head")).unwrap();
        let RunState::Closed { head: h, outcome } = &r.state else {
            panic!("{r:?}");
        };
        assert_eq!(
            (h.to_string().as_str(), outcome.as_str()),
            (head.trim(), OUTCOMES[i])
        );
    }
    let first: RunList = s.get("/v1/runs?limit=1").view();
    assert_eq!(first.runs, all.runs[..1]);
    let after = Digest(first.next.unwrap().0);
    let second: RunList = s.get(&format!("/v1/runs?after={after}&limit=1")).view();
    assert_eq!((&second.runs[..], second.next), (&all.runs[1..], None));
    let nobody = "0".repeat(64);
    assert_eq!(s.get(&format!("/v1/runs?after={nobody}")).status, 400);
    for id in [
        &nobody[..],
        "x",
        "%2e%2e",
        &after.to_string().to_uppercase(),
    ] {
        for tail in ["", "/events"] {
            let got = s.get(&format!("/v1/runs/{id}{tail}"));
            assert_eq!(
                (got.status, got.code()),
                (404, "no_such_run".into()),
                "{id}"
            );
        }
    }
    let info: EdgeInfo = s.get("/v1/edge").view();
    assert_eq!(info.routes.len(), ROUTES.len());
}

/// The bytes a client reads are the events log's, whole or from any event.
#[test]
fn the_stream_is_the_events_log_from_wherever_the_client_stopped() {
    let home = Home::full("events");
    let s = home.serve(&[]);
    for (i, id) in ids(&s).iter().enumerate() {
        let log = std::fs::read(home.run(RUNS[i].0).join(EVENTS_LOG)).unwrap();
        let log = verify(&log).unwrap().events;
        let path = format!("/v1/runs/{id}/events");
        let from = |n: usize| -> String {
            let one = |e| String::from_utf8(to_json(e)).unwrap();
            let all = log[n..].iter();
            all.map(|e| format!("id: {}\ndata: {}\n\n", e.seq, one(e)))
                .collect()
        };
        let got = s.get(&path);
        assert_eq!(
            got.field("content-type"),
            Some("text/event-stream; charset=utf-8")
        );
        assert_eq!(String::from_utf8(got.body).unwrap(), from(0));
        let last = log.len() - 1;
        for seq in [0, last / 2, last] {
            let got = s.ask(
                Some(VIEWER),
                &format!("GET {path}"),
                &format!("last-event-id: {seq}\r\n"),
            );
            assert_eq!(got.status, 200);
            assert_eq!(String::from_utf8(got.body).unwrap(), from(seq + 1), "{seq}");
        }
        for bad in [
            "-1",
            "01",
            "",
            "x",
            &log.len().to_string(),
            "1\r\nlast-event-id: 1",
        ] {
            let more = format!("last-event-id: {bad}\r\n");
            let got = s.ask(Some(VIEWER), &format!("GET {path}"), &more);
            assert_eq!(
                (got.status, got.code()),
                (400, "last_event_id".into()),
                "{bad}"
            );
        }
        let head = s.ask(Some(VIEWER), &format!("HEAD {path}"), "");
        assert_eq!((head.status, head.body.len()), (200, 0));
        let status: RunStatus = s.get(&format!("/v1/runs/{id}")).view();
        assert_eq!(status.events_head, last as u64);
        assert!(!status.seat);
    }
}

#[test]
fn a_receipt_names_its_run_and_the_chain_up_to_the_head() {
    let home = Home::full("receipts");
    let s = home.serve(&[]);
    for (i, id) in ids(&s).iter().enumerate() {
        let log = std::fs::read(home.run(RUNS[i].0).join(EVENTS_LOG)).unwrap();
        let events = verify(&log).unwrap().events;
        // The last event is the end, whose receipt is the last entry's again.
        let chain: Vec<Digest> = events[..events.len() - 1]
            .iter()
            .map(|e| e.receipt)
            .collect();
        for place in [0, chain.len() / 2, chain.len() - 1] {
            let r: ReceiptView = s.get(&format!("/v1/receipts/{}", chain[place])).view();
            assert_eq!(Digest(r.run.0).to_string(), *id);
            assert_eq!((r.log, r.place), (LogName::Loop, place as u64));
            assert_eq!(r.path, chain[place..]);
            assert_eq!(Some(&r.head), chain.last());
        }
    }
    for none in ["0".repeat(64), "x".into()] {
        assert_eq!(
            s.get(&format!("/v1/receipts/{none}")).code(),
            "no_such_receipt"
        );
    }
}

/// A folder changed after it was added, before the start or under the
/// running edge: listed as failed, 409, and none of it shown.
#[test]
fn a_run_that_does_not_verify_is_never_shown() {
    let home = Home::full("unverified");
    let s = home.serve(&[]);
    let ids = ids(&s);
    let head: RunStatus = s.get(&format!("/v1/runs/{}", ids[0])).view();
    let entry = head.agents[0].chain_head;
    let dir = home.run(RUNS[0].0);
    let refused = |s: &Served, why: &str| {
        for path in [
            format!("/v1/runs/{}", ids[0]),
            format!("/v1/runs/{}/events", ids[0]),
        ] {
            let got = s.get(&path);
            let e: EdgeError = got.view();
            assert_eq!(
                (got.status, e.code.as_str()),
                (409, "record_does_not_verify"),
                "{why}"
            );
            assert!(!e.detail.contains(home.0.to_str().unwrap()), "{}", e.detail);
        }
        let l: RunList = s.get("/v1/runs").view();
        assert!(matches!(l.runs[0].state, RunState::Failed { .. }), "{why}");
        assert!(matches!(l.runs[1].state, RunState::Closed { .. }), "{why}");
    };
    // One byte of the record, of the events log, and an end cut off.
    for file in ["loop.log", EVENTS_LOG] {
        let good = std::fs::read(dir.join(file)).unwrap();
        let mut bad = good.clone();
        bad[good.len() / 2] ^= 1;
        std::fs::write(dir.join(file), &bad).unwrap();
        refused(&s, file);
        std::fs::write(dir.join(file), &good[..good.len() - 1]).unwrap();
        refused(&s, "cut short");
        // Gone: the reader names the file, and the answer not where it is.
        std::fs::remove_file(dir.join(file)).unwrap();
        refused(&s, "no file");
        std::fs::write(dir.join(file), &good).unwrap();
        assert_eq!(s.get(&format!("/v1/runs/{}", ids[0])).status, 200);
    }
    // Another whole run in its folder, its own events log and all.
    let aside = home.0.join("aside");
    std::fs::rename(&dir, &aside).unwrap();
    home.put(RUNS[0].0, "evidence/harness/hw1/defaults-2b606f5");
    let (code, _) = home.om_ares(&["events", "fill", dir.to_str().unwrap()]);
    assert_eq!(code, Some(0));
    refused(&s, "another run");
    let got = s.get(&format!("/v1/receipts/{entry}"));
    assert_eq!(got.status, 409);
    // The right folder behind a link.
    std::fs::remove_dir_all(&dir).unwrap();
    std::os::unix::fs::symlink(&aside, &dir).unwrap();
    refused(&s, "a link");
    s.stop();
    std::fs::rename(home.0.join("auth.log"), home.0.join("auth-1.log")).unwrap();
    std::fs::remove_file(home.0.join("auth.log.head")).unwrap();
    // Started over it, the edge says so and serves the other.
    let s = home.serve(&[]);
    assert!(
        s.said.contains(&format!("run {} does not verify", ids[0])),
        "{}",
        s.said
    );
    refused(&s, "at the start");
    let e: EdgeError = s.get(&format!("/v1/receipts/{entry}")).view();
    assert_eq!(e.status, 404);
    assert!(e.detail.contains("1 did not"), "{}", e.detail);
}

#[test]
fn a_run_is_added_once_by_a_name_that_may_and_not_under_a_running_edge() {
    let home = Home::new("add");
    let (folder, from) = RUNS[0];
    home.put(folder, from);
    std::os::unix::fs::symlink(home.run(folder), home.run("link")).unwrap();
    for (who, folder, why) in [
        ("vic", folder, "a viewer adds no run"),
        ("nobody", folder, "no such name"),
        ("ann", "../runs/three-step", "never a path"),
        ("ann", "link", "is a link"),
        ("ann", "absent", "cannot be looked at"),
    ] {
        let (code, said) = home.add(who, folder);
        assert_eq!(code, Some(1), "{said}");
        assert!(said.contains(why), "{said}");
    }
    assert!(
        !home.run(folder).join(EVENTS_LOG).exists(),
        "a refusal wrote to the run"
    );
    let s = home.serve(&[]);
    assert_eq!(ids(&s).len(), 0);
    s.stop();
    assert_eq!(home.add("olga", folder).0, Some(0));
    home.put("again", from);
    for folder in [folder, "again"] {
        let (code, said) = home.add("olga", folder);
        assert!(code == Some(1) && said.contains("added before"), "{said}");
    }
    assert!(
        !home.run("again").join(EVENTS_LOG).exists(),
        "a refusal wrote to the run"
    );
    std::fs::remove_file(home.0.join("auth.log.head")).unwrap();
    std::fs::remove_file(home.0.join("auth.log")).unwrap();
    let s = home.serve(&[]);
    home.put(RUNS[1].0, RUNS[1].1);
    let (code, said) = home.add("ann", RUNS[1].0);
    assert!(
        code == Some(1) && said.contains("another om-ares holds"),
        "{said}"
    );
    assert_eq!(ids(&s).len(), 1);
    s.stop();
    // A second entry of which one byte is missing was never said to be done.
    assert_eq!(home.add("ann", RUNS[1].0).0, Some(0));
    let log = home.0.join("root/edge.log");
    let whole = std::fs::read(&log).unwrap();
    std::fs::write(&log, &whole[..whole.len() - 1]).unwrap();
    std::fs::remove_file(home.0.join("auth.log.head")).unwrap();
    std::fs::remove_file(home.0.join("auth.log")).unwrap();
    let s = home.serve(&[]);
    assert!(
        s.said
            .contains("an entry that was not finished; they were cut"),
        "{}",
        s.said
    );
    assert_eq!(ids(&s).len(), 1);
    s.stop();
    assert_eq!(home.add("ann", RUNS[1].0).0, Some(0));
    assert_eq!(std::fs::read(&log).unwrap(), whole);
}

/// Every file under `dir` and what it holds.
fn tree(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut all = BTreeMap::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            all.extend(tree(&p));
            all.insert(p, Vec::new());
        } else {
            let bytes = std::fs::read(&p).unwrap();
            all.insert(p, bytes);
        }
    }
    all
}

fn legs(v: &ReplayVerdict) -> Vec<(&str, LegVerdict)> {
    v.legs.iter().map(|l| (&l.name[..], l.verdict)).collect()
}

/// A run replays to the log it left, for the one who added it and an owner,
/// writes nothing to the run, and stands in `edge.log` with its answer.
#[test]
fn a_replay_is_for_its_own_operator_or_an_owner_and_is_written_down() {
    let home = Home::full("replay");
    let before = tree(&home.0.join("root/runs"));
    let s = home.serve(&[]);
    let ids = ids(&s);
    let mut said = Vec::new();
    for (i, id) in ids.iter().enumerate() {
        let line = format!("POST /v1/runs/{id}/replay");
        let got = s.ask(Some(OTHER), &line, "");
        assert_eq!((got.status, got.code()), (403, "not_your_run".into()));
        assert_eq!(s.ask(Some(VIEWER), &line, "").status, 403);
        for who in [OPERATOR, OWNER] {
            let got = s.ask(Some(who), &line, "");
            let v: ReplayVerdict = got.view();
            assert_eq!(Digest(v.run.0).to_string(), *id);
            let pass = LegVerdict::Pass;
            assert_eq!(legs(&v), [("record", pass), ("loop", pass)], "{i}: {v:?}");
            assert_eq!(v.verdict, pass);
            assert_eq!(v.edge_seq, 2 + said.len() as u64);
            said.push((v, got.body, who));
        }
    }
    let nobody = format!("POST /v1/runs/{}/replay", "0".repeat(64));
    assert_eq!(s.ask(Some(OWNER), &nobody, "").code(), "no_such_run");
    let get = s.get(&format!("/v1/runs/{}/replay", ids[0]));
    assert_eq!((get.status, get.field("allow")), (403, None));
    s.stop();
    assert_eq!(tree(&home.0.join("root/runs")), before);
    // What was refused is in the gate's log or nowhere; what was done is here.
    let acts = home.acts();
    assert_eq!(acts.replays().len(), said.len());
    for (r, (v, body, who)) in acts.replays().iter().zip(&said) {
        assert_eq!((r.seq, r.run, r.verdict), (v.edge_seq, v.run, v.verdict));
        let name = if *who == OWNER { "olga" } else { "ann" };
        assert_eq!(r.name, name);
        let digest = CredentialDigest::of(who.as_bytes()).digest();
        assert_eq!(r.principal.0, digest.0);
        assert_eq!(r.answer.0, om_harness::sha256(body).0);
    }
    drop(acts);
    // The entries are behind the runs' ones and the next run comes after them.
    home.put("third", "evidence/harness/hw1/defaults-2b606f5");
    let (code, said) = home.add("ann", "third");
    assert!(code == Some(0) && said.contains("as entry 6 by"), "{said}");
}

/// What the record's own check does not look at is what a replay is for: the
/// plan and the store. Each fault is told by its leg and mends nothing.
#[test]
fn a_replay_tells_a_changed_store_plan_or_record_by_its_leg() {
    let home = Home::full("replay-bad");
    let s = home.serve(&[]);
    let id = &ids(&s)[0];
    let dir = home.run(RUNS[0].0);
    let ask = |want: &[(&str, LegVerdict)], words: &str| {
        let got = s.ask(Some(OWNER), &format!("POST /v1/runs/{id}/replay"), "");
        assert_eq!(got.status, 200);
        let v: ReplayVerdict = got.view();
        assert_eq!((&legs(&v)[..], v.verdict), (want, LegVerdict::Fail));
        let fault = v.legs.last().unwrap().first_fault.clone().unwrap();
        assert!(fault.contains(words), "{fault}");
        assert!(!fault.contains(home.0.to_str().unwrap()), "{fault}");
    };
    let of_loop = [("record", LegVerdict::Pass), ("loop", LegVerdict::Fail)];
    let mut stored: Vec<_> = tree(&dir.join("store")).into_iter().collect();
    stored.sort_by_key(|(_, b)| b.len());
    let (file, good) = stored.pop().unwrap();
    let mut bad = good.clone();
    bad[good.len() / 2] ^= 1;
    std::fs::write(&file, &bad).unwrap();
    ask(&of_loop, "do not hash to the digest");
    std::fs::write(&file, &good).unwrap();
    // Each gone in its turn: what the machine reads and what it would write.
    stored.push((file, good));
    for (file, good) in &stored {
        std::fs::remove_file(file).unwrap();
        ask(&of_loop, "not hold");
        assert!(!file.exists(), "a replay mended the store");
        std::fs::write(file, good).unwrap();
    }
    let store = dir.join("store");
    std::fs::rename(&store, home.0.join("aside")).unwrap();
    ask(&of_loop, "store is not there (ARES_ROOT/runs/");
    assert!(!store.exists(), "a replay made a folder");
    std::fs::rename(home.0.join("aside"), &store).unwrap();
    let plan = std::fs::read(dir.join("plan.bin")).unwrap();
    std::fs::copy(home.run(RUNS[1].0).join("plan.bin"), dir.join("plan.bin")).unwrap();
    ask(&of_loop, "of another plan");
    std::fs::remove_file(dir.join("plan.bin")).unwrap();
    ask(&of_loop, "plan cannot be read");
    std::fs::write(dir.join("plan.bin"), &plan).unwrap();
    for file in ["loop.log", EVENTS_LOG] {
        let good = std::fs::read(dir.join(file)).unwrap();
        std::fs::write(dir.join(file), &good[..good.len() - 1]).unwrap();
        ask(&[("record", LegVerdict::Fail)], "");
        std::fs::write(dir.join(file), &good).unwrap();
    }
    let got = s.ask(Some(OWNER), &format!("POST /v1/runs/{id}/replay"), "");
    let v: ReplayVerdict = got.view();
    assert_eq!(
        (v.verdict, v.edge_seq),
        (LegVerdict::Pass, 8 + stored.len() as u64)
    );
}

#[test]
fn the_facts_sheet_is_served_as_it_was_made_or_the_edge_does_not_start() {
    let home = Home::new("facts");
    let sheet = format!(
        "# Facts\n\nfrom ONE_MIND.md at commit `{}`.\n",
        "ab".repeat(32)
    );
    std::fs::write(home.0.join("facts.md"), &sheet).unwrap();
    let s = home.serve(&["--facts", "facts.md"]);
    let f: FactsSheet = s.get("/v1/facts").view();
    assert_eq!((f.body, f.generated_from), (sheet, "ab".repeat(32)));
    s.stop();
}

#[test]
fn it_does_not_start_open_to_a_network_without_a_gate_or_with_its_log_in_the_root() {
    let home = Home::new("start");
    let base = |listen: &'static str, log: &'static str| {
        vec![
            "serve",
            "--listen",
            listen,
            "--root",
            "root",
            "--principals",
            "principals",
            "--auth-log",
            log,
        ]
    };
    std::fs::write(home.0.join("no-commit.md"), "# Facts\n").unwrap();
    let mut facts = base("127.0.0.1:0", "a.log");
    facts.extend(["--facts", "no-commit.md"]);
    let mut waiver = base("127.0.0.1:0", "b.log");
    waiver.push("--unauthenticated-listen");
    let mut inline = base("127.0.0.1:0", "b.log");
    inline.push("--token=a-secret");
    for (args, code, why) in [
        (base("0.0.0.0:0", "b.log"), 1, "not a loopback address"),
        (base("127.0.0.1:0", "root/auth.log"), 1, "inside the root"),
        (facts, 1, "does not name the commit"),
        (waiver, 2, "no flag --unauthenticated-listen"),
        (inline, 2, "no flag --token here"),
        (
            base("127.0.0.1:0", "b.log")[..7].to_vec(),
            2,
            "--auth-log is missing",
        ),
    ] {
        let (got, said) = home.om_ares(&args);
        assert_eq!(got, Some(code), "{said}");
        assert!(said.contains(why) && !said.contains("a-secret"), "{said}");
    }
    // A log is written once, so a start that is refused makes none: here also
    // with the address taken, and with the edge's own log held by another.
    let s = home.serve(&[]);
    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let at: &'static str = taken.local_addr().unwrap().to_string().leak();
    for listen in [at, "127.0.0.1:0"] {
        let (got, said) = home.om_ares(&base(listen, "b.log"));
        assert_eq!(got, Some(1), "{said}");
    }
    s.stop();
    for log in ["a.log", "b.log", "root/auth.log"] {
        assert!(!home.0.join(log).exists(), "{log}");
    }
}

/// What was cut off the edge's log is said, and only when something was; and
/// a start on this system does not say it cannot hide its memory.
#[test]
fn what_is_cut_off_the_log_is_said() {
    let home = Home::new("torn");
    for (folder, from) in RUNS {
        home.put(folder, from);
    }
    let (code, said) = home.add("ann", RUNS[0].0);
    assert_eq!(code, Some(0), "{said}");
    assert!(!said.contains("unfinished"), "{said}");
    let mut log = std::fs::OpenOptions::new()
        .append(true)
        .open(home.0.join("root/edge.log"))
        .unwrap();
    log.write_all(&[9, 0, 0]).unwrap();
    drop(log);
    let (code, said) = home.add("ann", RUNS[1].0);
    assert_eq!(code, Some(0), "{said}");
    assert!(said.contains("3 bytes of an unfinished entry"), "{said}");
    let s = home.serve(&[]);
    #[cfg(target_os = "linux")]
    assert!(!s.said.contains("no way to hide"), "{}", s.said);
    s.stop();
}
