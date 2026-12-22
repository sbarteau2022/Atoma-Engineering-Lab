//! The live proof: the library client against a real Qdrant server and the
//! export against a real OpenTelemetry Collector, both started here on
//! loopback from binaries the caller names.
//!
//! Every test is `#[ignore]`d: each needs a server binary that the build
//! does not carry. Run them with `scripts/hosted/live.sh` (which fetches the
//! pinned binaries with `scripts/hosted/fetch_servers.py`, checks their
//! SHA-256 and sets the two variables below), or by hand:
//!
//! ```text
//! OM_HOSTED_QDRANT_BIN=/path/to/qdrant OM_HOSTED_OTELCOL_BIN=/path/to/otelcol \
//!   cargo test -p om-hosted --features tls,edge --test live -- --ignored --test-threads=1
//! ```
//!
//! A variable that is unset fails the test by name: nothing here stands in
//! for a server. The TLS tests make a certificate authority and a server
//! certificate for 127.0.0.1 with `openssl` in a scratch folder.
//!
//! Provenance: written in this repository (2026-12-20, packets LIB-H and
//! OBS-3); the servers are upstream binaries pinned by SHA-256 in
//! `scripts/hosted/fetch_servers.py`, not carried in the repository.

mod common;

use common::{recorded_runs, scratch, snapshot};
use om_hosted::endpoint::{Endpoint, Secret};
use om_hosted::entry::{hex, ResearchEntry};
use om_hosted::export::{export, read_cursor, Target, TRACES_PATH};
use om_hosted::http::Client;
use om_hosted::library::{Library, KEY_HEADER, MAX_ANSWER};
use om_hosted::otlp::EXPORTED;
use om_hosted::queue::{Kind, Queue, Role};
use om_ir::harness::Digest32;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

const KEY: &str = "live-qdrant-key-5d2c";
const KEY_ENV: &str = "OM_HOSTED_LIVE_QDRANT_KEY";
const PROMPT: &str = "Please read the design notes of the owner and summarise them for me";
const PATH: &str = "/home/owner/atoma/private/notes.md";
const SECRET: &str = "om-planted-secret-7f3a9c2e1b4d6a80";

fn binary(var: &str) -> PathBuf {
    let p = std::env::var(var).unwrap_or_else(|_| {
        panic!(
            "{var} is unset: name the server binary (scripts/hosted/live.sh fetches and checks it)"
        )
    });
    let p = PathBuf::from(p);
    assert!(p.is_file(), "{var} names no file: {}", p.display());
    p
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// A server process, stopped when dropped.
struct Server {
    child: Child,
    log: PathBuf,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Server {
    fn start(bin: &Path, args: &[&str], dir: &Path, port: u16) -> Server {
        let log = dir.join("server.log");
        let out = std::fs::File::create(&log).unwrap();
        let child = Command::new(bin)
            .args(args)
            .current_dir(dir)
            .stdin(Stdio::null())
            .stdout(out.try_clone().unwrap())
            .stderr(out)
            .spawn()
            .unwrap_or_else(|e| panic!("{} did not start: {e}", bin.display()));
        let mut s = Server { child, log };
        let t = Instant::now();
        while TcpStream::connect(("127.0.0.1", port)).is_err() {
            if let Some(status) = s.child.try_wait().unwrap() {
                panic!(
                    "the server exited ({status}): {}",
                    std::fs::read_to_string(&s.log).unwrap_or_default()
                );
            }
            assert!(
                t.elapsed() < Duration::from_secs(60),
                "the server never listened on {port}"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
        s
    }
}

/// A CA and a server certificate for 127.0.0.1 under `dir/tls`.
fn certificates(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let tls = dir.join("tls");
    std::fs::create_dir_all(&tls).unwrap();
    let run = |args: &[&str]| {
        let o = Command::new("openssl")
            .args(args)
            .current_dir(&tls)
            .output()
            .expect("openssl");
        assert!(
            o.status.success(),
            "openssl {args:?}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
    };
    run(&[
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-keyout",
        "ca.key",
        "-out",
        "ca.pem",
        "-days",
        "2",
        "-subj",
        "/CN=om-hosted live test authority",
    ]);
    run(&[
        "req",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-keyout",
        "server.key",
        "-out",
        "server.csr",
        "-subj",
        "/CN=127.0.0.1",
    ]);
    std::fs::write(tls.join("ext.cnf"), "subjectAltName=IP:127.0.0.1\nbasicConstraints=CA:FALSE\nkeyUsage=digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\n").unwrap();
    run(&[
        "x509",
        "-req",
        "-in",
        "server.csr",
        "-CA",
        "ca.pem",
        "-CAkey",
        "ca.key",
        "-CAcreateserial",
        "-out",
        "server.pem",
        "-days",
        "2",
        "-extfile",
        "ext.cnf",
    ]);
    (
        tls.join("ca.pem"),
        tls.join("server.pem"),
        tls.join("server.key"),
    )
}

fn qdrant(dir: &Path, tls: Option<(&Path, &Path)>) -> (Server, u16) {
    let port = free_port();
    let grpc = free_port();
    let mut cfg = format!(
        "service:\n  host: 127.0.0.1\n  http_port: {port}\n  grpc_port: {grpc}\n  api_key: {KEY}\n"
    );
    if tls.is_some() {
        cfg.push_str("  enable_tls: true\n");
    }
    cfg.push_str("storage:\n  storage_path: ./storage\n  snapshots_path: ./snapshots\ntelemetry_disabled: true\n");
    if let Some((cert, key)) = tls {
        cfg.push_str(&format!(
            "tls:\n  cert: {}\n  key: {}\n",
            cert.display(),
            key.display()
        ));
    }
    std::fs::write(dir.join("config.yaml"), cfg).unwrap();
    let s = Server::start(
        &binary("OM_HOSTED_QDRANT_BIN"),
        &["--config-path", "config.yaml"],
        dir,
        port,
    );
    (s, port)
}

fn client(url: &str, key: Option<&str>, ca: Option<&Path>) -> Client {
    let key = key.map(|k| {
        std::env::set_var(KEY_ENV, k);
        (KEY_HEADER.to_string(), Secret::from_env(KEY_ENV).unwrap())
    });
    Client::new(
        Endpoint::parse(url, "--url").unwrap(),
        key,
        Duration::from_secs(20),
        ca,
    )
    .unwrap()
}

fn library(port: u16, collection: &str) -> Library {
    Library::new(
        client(&format!("http://127.0.0.1:{port}"), Some(KEY), None),
        collection,
    )
    .unwrap()
}

/// Waits until the server answers a call (it listens before it is ready).
fn ready(lib: &Library) {
    let t = Instant::now();
    loop {
        match lib.exists() {
            Ok(_) => return,
            Err(e) => {
                assert!(t.elapsed() < Duration::from_secs(60), "never ready: {e}");
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    }
}

fn entry(source: &str, text: &str, receipt: u8) -> ResearchEntry {
    ResearchEntry::new(source, "2026-12-20", Digest32([receipt; 32]), text, &[]).unwrap()
}

const SRC_A: &str = "https://qdrant.tech/documentation/inference/inference-bm25/";
const SRC_B: &str = "https://opentelemetry.io/docs/specs/otlp/";

#[test]
#[ignore = "needs a Qdrant server binary: OM_HOSTED_QDRANT_BIN (scripts/hosted/live.sh)"]
fn the_queue_sends_once_supersedes_and_the_query_reads_back() {
    let dir = scratch("live-qdrant");
    let (_s, port) = qdrant(&dir, None);
    let lib = library(port, "research");
    ready(&lib);

    // First send: the collection is made, the entry is sent.
    let mut q = Queue::open(&dir.join("queue")).unwrap();
    let a = entry(SRC_A, "Qdrant computes BM25 sparse vectors on the server with the model qdrant/bm25 and an idf modifier on the collection.", 1);
    let b = entry(SRC_B, "OTLP over HTTP posts protobuf or JSON export requests to the path /v1/traces on port 4318.", 2);
    q.enqueue(Role::Orchestrator, a.clone()).unwrap();
    q.enqueue(Role::Orchestrator, b.clone()).unwrap();
    let r = q.send(&lib).unwrap();
    println!("first send: {r:?}");
    assert!(r.collection_made);
    assert_eq!((r.sent.len(), r.present.len(), r.failed.len()), (2, 0, 0));
    assert!(q.pending().is_empty());
    // The body on disk is the body that was sent.
    for rec in q.records() {
        if let Kind::Sent { body, .. } = &rec.kind {
            assert!(q.body_path(body).is_file());
        }
    }

    // A second queue holding the same entry: present, not sent twice.
    let mut q2 = Queue::open(&dir.join("queue2")).unwrap();
    q2.enqueue(Role::Orchestrator, a.clone()).unwrap();
    let r2 = q2.send(&lib).unwrap();
    println!("second queue, same entry: {r2:?}");
    assert_eq!((r2.sent.len(), r2.present.len()), (0, 1));
    assert_eq!(
        lib.by_source(SRC_A).unwrap().len(),
        1,
        "one point for the source"
    );

    // The query reads both back, checked, with their receipts.
    let ans = lib.query("BM25 sparse vectors idf", 8).unwrap();
    println!(
        "query: hits={} superseded={} answer={}",
        ans.hits.len(),
        ans.superseded.len(),
        hex(&ans.digest())
    );
    assert_eq!(ans.hits[0].point, a.point());
    assert_eq!(ans.hits[0].receipt, a.receipt());
    assert_eq!(ans.hits[0].text, a.text());

    // The source changed: the new entry supersedes the old by reference, and
    // the query no longer returns the old one.
    let a2 = entry(SRC_A, "Qdrant computes BM25 sparse vectors on the server (model qdrant/bm25); the collection needs the idf modifier, and a document is tokenized on the server.", 3);
    q.enqueue(Role::Orchestrator, a2.clone()).unwrap();
    let r3 = q.send(&lib).unwrap();
    println!("changed source: {r3:?}");
    assert_eq!(r3.sent, vec![(a2.point(), vec![a.point()])]);
    let ans = lib.query("BM25 sparse vectors idf modifier", 8).unwrap();
    println!(
        "query after the change: hits={} superseded={:?}",
        ans.hits.len(),
        ans.superseded.iter().map(|p| p.text()).collect::<Vec<_>>()
    );
    assert!(
        ans.hits.iter().all(|h| h.point != a.point()),
        "the old entry came back"
    );
    assert!(ans.hits.iter().any(|h| h.point == a2.point()));
    assert_eq!(ans.superseded, vec![a.point()]);
    assert_eq!(
        ans.hits
            .iter()
            .find(|h| h.point == a2.point())
            .unwrap()
            .supersedes,
        vec![a.point()]
    );

    // The pull is kept by digest and read back equal.
    let (pull, path) = om_hosted::pull::record(&dir.join("pulls"), &ans).unwrap();
    let (again, read) = om_hosted::pull::read_record(&path).unwrap();
    assert_eq!((again, &read), (pull, &ans));
    let entries = om_hosted::pull::memory_entries(&ans, pull).unwrap();
    assert_eq!(entries.len(), ans.hits.len());
    commit_and_recall(&dir.join("memory"), &entries, &a2);

    // No key in anything written.
    for (p, bytes) in snapshot(&dir.join("queue"))
        .into_iter()
        .chain(snapshot(&dir.join("pulls")))
    {
        assert!(
            !String::from_utf8_lossy(&bytes).contains(KEY),
            "{}",
            p.display()
        );
    }
    drop(_s);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "edge")]
fn commit_and_recall(dir: &Path, entries: &[om_memory::Entry], newest: &ResearchEntry) {
    let mut m = om_memory::open(dir).unwrap();
    for e in entries {
        m.commit(e).unwrap();
    }
    m.flush().unwrap();
    let got = m.recall("idf modifier tokenized", 4).unwrap();
    println!("memory recall: hits={}", got.hits().len());
    let top = &got.hits()[0].entry;
    assert!(
        top.summary().starts_with(newest.text()),
        "{}",
        top.summary()
    );
    assert!(top.summary().contains(newest.source()));
    assert!(
        top.sources().contains(&newest.receipt()),
        "the receipt travels into memory"
    );
}

#[cfg(not(feature = "edge"))]
fn commit_and_recall(dir: &Path, entries: &[om_memory::Entry], _newest: &ResearchEntry) {
    // Without the store, the commit is refused by name (no silent skip).
    let why = om_memory::open(dir).err().unwrap().to_string();
    assert!(why.contains("feature=edge"), "{why}");
    assert!(!entries.is_empty());
}

#[test]
#[ignore = "needs a Qdrant server binary: OM_HOSTED_QDRANT_BIN (scripts/hosted/live.sh)"]
fn planted_points_on_a_real_server_are_refused() {
    let dir = scratch("live-planted");
    let (_s, port) = qdrant(&dir, None);
    let e = entry(
        SRC_B,
        "OTLP JSON encodes trace and span ids as hex strings, not base64.",
        7,
    );
    let good = String::from_utf8(Library::upsert_body(&e, &[])).unwrap();
    let receipt = format!("\"receipt\":\"{}\",", hex(&e.receipt()));
    let payload_text = format!("\"text\":\"{}\",\"supersedes\"", e.text());
    let plants = [
        ("no_receipt", good.replace(&receipt, ""), "no receipt"),
        (
            "zero_receipt",
            good.replace(&hex(&e.receipt()), &"0".repeat(64)),
            "no receipt",
        ),
        (
            "changed_text",
            good.replace(
                &payload_text,
                "\"text\":\"OTLP JSON encodes ids as base64.\",\"supersedes\"",
            ),
            "changed after admission",
        ),
        (
            "old_schema",
            good.replace("\"schema\":1", "\"schema\":0"),
            "found_schema=0",
        ),
    ];
    for (name, body, expect) in plants {
        assert_ne!(body, good, "{name}: the plant changed nothing");
        let lib = library(port, name);
        ready(&lib);
        lib.ensure().unwrap();
        let c = client(&format!("http://127.0.0.1:{port}"), Some(KEY), None);
        let r = c
            .call(
                "PUT",
                &format!("/collections/{name}/points?wait=true"),
                Some(body.as_bytes()),
                MAX_ANSWER,
            )
            .unwrap();
        assert_eq!(
            r.status,
            200,
            "{name}: {}",
            String::from_utf8_lossy(&r.body)
        );
        let why = lib.query("trace span ids hex", 4).unwrap_err().to_string();
        println!("{name}: {why}");
        assert!(why.contains(expect), "{name}: {why}");
        assert!(!why.contains(KEY));
    }
    // A wrong key: refused by the server, and neither key is in the error.
    let wrong = Library::new(
        client(
            &format!("http://127.0.0.1:{port}"),
            Some("not-the-key-41"),
            None,
        ),
        "research",
    )
    .unwrap();
    let why = wrong.query("anything at all", 2).unwrap_err().to_string();
    println!("wrong key: {why}");
    assert!(
        why.contains("status=401") || why.contains("status=403"),
        "{why}"
    );
    assert!(
        !why.contains("not-the-key-41") && !why.contains(KEY),
        "{why}"
    );
    drop(_s);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "needs a Qdrant server binary: OM_HOSTED_QDRANT_BIN (scripts/hosted/live.sh)"]
fn a_failed_send_is_resent_from_the_queue() {
    let dir = scratch("live-resend");
    let mut q = Queue::open(&dir.join("queue")).unwrap();
    let e = entry(
        SRC_A,
        "Qdrant scroll pages through points with a filter and next_page_offset.",
        9,
    );
    q.enqueue(Role::Orchestrator, e.clone()).unwrap();
    // The server is not up yet: the send fails, the entry stays pending.
    let dead = library(free_port(), "research");
    let first = q.send(&dead);
    println!("send to a closed port: {first:?}");
    assert!(first.is_err() || !first.as_ref().unwrap().failed.is_empty());
    assert_eq!(q.pending().len(), 1);
    // The server comes up; the same queue sends it, once.
    let (_s, port) = qdrant(&dir, None);
    let lib = library(port, "research");
    ready(&lib);
    let r = q.send(&lib).unwrap();
    println!("resend: {r:?}");
    assert_eq!(r.sent.len(), 1);
    assert!(q.pending().is_empty());
    let r = q.send(&lib).unwrap();
    assert_eq!(
        (r.sent.len(), r.present.len()),
        (0, 0),
        "nothing pending, nothing sent"
    );
    // The chain survives a reopen and still says sent.
    let q = Queue::open(&dir.join("queue")).unwrap();
    assert!(q.pending().is_empty());
    drop(_s);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "needs a Qdrant server binary (OM_HOSTED_QDRANT_BIN) and openssl; build with --features tls"]
fn the_library_over_tls_needs_the_authority() {
    if !cfg!(feature = "tls") {
        panic!("build with --features tls: this test proves the TLS path");
    }
    let dir = scratch("live-qdrant-tls");
    let (ca, cert, key) = certificates(&dir);
    let (_s, port) = qdrant(&dir, Some((&cert, &key)));
    let url = format!("https://127.0.0.1:{port}");
    let lib = Library::new(client(&url, Some(KEY), Some(&ca)), "research").unwrap();
    ready(&lib);
    let mut q = Queue::open(&dir.join("queue")).unwrap();
    let e = entry(
        SRC_B,
        "The OTLP default HTTP port is 4318; JSON field names are lowerCamelCase.",
        4,
    );
    q.enqueue(Role::Orchestrator, e.clone()).unwrap();
    let r = q.send(&lib).unwrap();
    assert_eq!(r.sent.len(), 1, "{r:?}");
    let ans = lib.query("OTLP default port", 2).unwrap();
    println!(
        "over TLS: hits={} answer={}",
        ans.hits.len(),
        hex(&ans.digest())
    );
    assert_eq!(ans.hits[0].point, e.point());
    // Without the authority, the platform roots do not trust it.
    let untrusted = Library::new(client(&url, Some(KEY), None), "research").unwrap();
    let why = untrusted
        .query("OTLP default port", 2)
        .unwrap_err()
        .to_string();
    println!("without --ca: {why}");
    assert!(why.contains("TLS") || why.contains("certificate"), "{why}");
    assert!(!why.contains(KEY));
    drop(_s);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "needs a Qdrant server binary (OM_HOSTED_QDRANT_BIN); runs the om-loop library verbs in process"]
fn the_library_command_submits_sends_and_pulls() {
    let dir = scratch("live-command");
    let (_s, port) = qdrant(&dir, None);
    ready(&library(port, "research"));
    std::env::set_var(KEY_ENV, KEY);
    let url = format!("http://127.0.0.1:{port}");
    let text = dir.join("finding.txt");
    std::fs::write(
        &text,
        "The GenAI semantic conventions name a chat span gen_ai.operation.name=chat.",
    )
    .unwrap();
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let queue = dir.join("queue").display().to_string();
    let submit = s(&[
        "submit",
        "--queue",
        &queue,
        "--role",
        "orchestrator",
        "--source",
        "https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/",
        "--date-read",
        "2026-12-20",
        "--receipt",
        &"ab".repeat(32),
        "--text-file",
        &text.display().to_string(),
        "--key-env",
        KEY_ENV,
    ]);
    assert_eq!(om_hosted::command::library(&submit), ExitCode::SUCCESS);
    // The same entry again is refused: it is already queued.
    assert_eq!(om_hosted::command::library(&submit), ExitCode::from(1));
    // An agent may not queue.
    let mut agent = submit.clone();
    agent[4] = "agent".into();
    assert_eq!(om_hosted::command::library(&agent), ExitCode::from(1));
    let send = s(&[
        "send",
        "--queue",
        &queue,
        "--role",
        "orchestrator",
        "--url",
        &url,
        "--collection",
        "research",
        "--key-env",
        KEY_ENV,
    ]);
    assert_eq!(om_hosted::command::library(&send), ExitCode::SUCCESS);
    let record = dir.join("pulls").display().to_string();
    let mut query = s(&[
        "query",
        "--url",
        &url,
        "--collection",
        "research",
        "--record",
        &record,
        "--query",
        "chat span operation name",
        "--k",
        "4",
        "--key-env",
        KEY_ENV,
    ]);
    let memory = dir.join("memory").display().to_string();
    query.extend(s(&["--memory", &memory]));
    let code = om_hosted::command::library(&query);
    if cfg!(feature = "edge") {
        assert_eq!(code, ExitCode::SUCCESS);
    } else {
        assert_eq!(
            code,
            ExitCode::from(1),
            "without the store the commit is refused"
        );
    }
    assert_eq!(
        om_hosted::command::library(&s(&["show", "--queue", &queue])),
        ExitCode::SUCCESS
    );
    drop(_s);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------- the export

fn otelcol(dir: &Path, tls: Option<(&Path, &Path)>) -> (Server, u16, PathBuf) {
    let port = free_port();
    let out = dir.join("spans.json");
    let tls_block = match tls {
        Some((cert, key)) => format!(
            "\n        tls:\n          cert_file: {}\n          key_file: {}",
            cert.display(),
            key.display()
        ),
        None => String::new(),
    };
    let cfg = format!(
        "receivers:\n  otlp:\n    protocols:\n      http:\n        endpoint: 127.0.0.1:{port}{tls_block}\n\
         exporters:\n  file:\n    path: {}\n\
         service:\n  telemetry:\n    metrics:\n      level: none\n  pipelines:\n    traces:\n      receivers: [otlp]\n      exporters: [file]\n",
        out.display()
    );
    std::fs::write(dir.join("otelcol.yaml"), cfg).unwrap();
    let s = Server::start(
        &binary("OM_HOSTED_OTELCOL_BIN"),
        &["--config", "otelcol.yaml"],
        dir,
        port,
    );
    (s, port, out)
}

fn wait_for(path: &Path, spans: usize) -> String {
    let t = Instant::now();
    loop {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        if text.matches("\"spanId\"").count() >= spans {
            return text;
        }
        assert!(
            t.elapsed() < Duration::from_secs(30),
            "the collector wrote {} spans: {text}",
            text.matches("\"spanId\"").count()
        );
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn indexed(dir: &Path) -> (Vec<PathBuf>, PathBuf) {
    let runs = recorded_runs(&dir.join("runs"));
    let db = dir.join("telemetry.sqlite");
    let folders: Vec<&Path> = runs.iter().map(PathBuf::as_path).collect();
    om_telemetry::index_all(&folders, &db).unwrap();
    let c = rusqlite::Connection::open(&db).unwrap();
    c.execute(&format!("UPDATE tool_call SET tool_name = '{PROMPT}'"), [])
        .unwrap();
    c.execute(&format!("UPDATE run SET summary_label = '{PATH}'"), [])
        .unwrap();
    c.execute(
        &format!("UPDATE decision SET choice = '{PATH} {SECRET}'"),
        [],
    )
    .unwrap();
    (runs, db)
}

fn check_collected(text: &str) {
    // What the collector holds came from the allow-list only.
    for key in collected_keys(text) {
        assert!(
            EXPORTED.iter().any(|f| f.key == key),
            "{key} reached the collector"
        );
    }
    for planted in [PROMPT, PATH, SECRET, "/home/", "om-planted-secret"] {
        assert!(!text.contains(planted), "{planted} reached the collector");
    }
    for name in [
        "\"invoke_agent\"",
        "\"chat\"",
        "\"execute_tool\"",
        "gen_ai.usage.input_tokens",
        "om.decision",
    ] {
        assert!(
            text.contains(name),
            "{name} missing from the collector's file"
        );
    }
}

/// The attribute keys in the collector's file (`{"key":"...","value":`).
fn collected_keys(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for part in text.split("{\"key\":\"").skip(1) {
        if let Some(end) = part.find('"') {
            out.push(part[..end].to_string());
        }
    }
    out
}

#[test]
#[ignore = "needs an OpenTelemetry Collector binary: OM_HOSTED_OTELCOL_BIN (scripts/hosted/live.sh)"]
fn the_export_reaches_a_real_collector_and_changes_no_receipt() {
    let dir = scratch("live-otel");
    let (runs, db) = indexed(&dir);
    let before: Vec<_> = runs.iter().map(|r| snapshot(r)).collect();
    let (s, port, out) = otelcol(&dir, None);
    let c = client(&format!("http://127.0.0.1:{port}"), None, None);
    let cursor = dir.join("cursor");
    let t = Instant::now();
    let report = loop {
        match export(
            &db,
            Target::Endpoint(&c),
            &cursor,
            1_766_000_000_000_000_000,
            2,
        ) {
            Ok(r) => break r,
            Err(e) => {
                assert!(t.elapsed() < Duration::from_secs(30), "{e}");
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    };
    println!("export to {TRACES_PATH}: {report:?}");
    assert_eq!((report.runs_sent, report.spans_rejected), (3, 0));
    let spans = count_spans(&db);
    let text = wait_for(&out, spans);
    println!(
        "collector file: {} bytes, {} spans",
        text.len(),
        text.matches("\"spanId\"").count()
    );
    check_collected(&text);
    for (r, b) in runs.iter().zip(&before) {
        assert_eq!(&snapshot(r), b, "{} changed", r.display());
    }
    assert_eq!(read_cursor(&cursor).unwrap().len(), 3);
    let again = export(&db, Target::Endpoint(&c), &cursor, 1, 2).unwrap();
    assert_eq!((again.runs_sent, again.already_sent), (0, 3));
    drop(s);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Spans the store yields: a run span, one per model call, one per tool call.
fn count_spans(db: &Path) -> usize {
    let c = rusqlite::Connection::open(db).unwrap();
    let n = |sql: &str| c.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap() as usize;
    n("SELECT COUNT(*) FROM run WHERE outcome IS NOT NULL")
        + n("SELECT COUNT(*) FROM model_call")
        + n("SELECT COUNT(*) FROM tool_call")
}

#[test]
#[ignore = "needs an OpenTelemetry Collector binary (OM_HOSTED_OTELCOL_BIN) and openssl; build with --features tls"]
fn the_export_over_tls_reaches_a_real_collector() {
    if !cfg!(feature = "tls") {
        panic!("build with --features tls: this test proves the TLS path");
    }
    let dir = scratch("live-otel-tls");
    let (ca, cert, key) = certificates(&dir);
    let (runs, db) = indexed(&dir);
    let (s, port, out) = otelcol(&dir, Some((&cert, &key)));
    let url = format!("https://127.0.0.1:{port}");
    // Without the authority: refused, and the cursor does not move.
    let untrusted = client(&url, None, None);
    let why = export(
        &db,
        Target::Endpoint(&untrusted),
        &dir.join("cursor"),
        1,
        16,
    )
    .unwrap_err()
    .to_string();
    println!("without --ca: {why}");
    assert!(read_cursor(&dir.join("cursor")).unwrap().is_empty());
    let c = client(&url, None, Some(&ca));
    let report = export(
        &db,
        Target::Endpoint(&c),
        &dir.join("cursor"),
        1_766_000_000_000_000_000,
        16,
    )
    .unwrap();
    println!("export over TLS: {report:?}");
    assert_eq!(report.runs_sent, 3);
    let text = wait_for(&out, count_spans(&db));
    check_collected(&text);
    assert_eq!(runs.len(), 3);
    drop(s);
    let _ = std::fs::remove_dir_all(&dir);
}
