//! The limits of the listener (packet XPORT-1), driven at the real binary:
//! each named attack shape is sent to it by hand, and the limit that answers
//! it is seen to answer.
//!
//! Every shape first gets an honest answer from the same driver, so a frame
//! written wrongly fails the test and does not pass it.
//!
//! Provenance: written in this repository (2026-12-24, packet XPORT-1, card
//! evidence/review/xport-r22.txt).

mod common;

use common::h2raw::*;
use common::process::{http, listen_addr, Server};
use om_edge::limits::{EdgeLimits, LimitField};
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

const SECOND: Duration = Duration::from_secs(1);
const LONG: Duration = Duration::from_secs(10);

/// The two tests that park a whole body budget (64 MiB) in loopback socket
/// buffers take this lock, so they never hold it at once. Together they need
/// 128 MiB of kernel buffers, which is the whole mbuf cluster pool of an 8 GB
/// M1 (kern.ipc.nmbclusters 65536 x 2 KiB): run side by side there, a write
/// fails with ENOBUFS (errno 55) and the test fails for the host, not the
/// server. Linux CI has room for both, which is why only the Mac saw it
/// (night of 2026-12-26).
static WHOLE_BUDGET: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn whole_budget() -> std::sync::MutexGuard<'static, ()> {
    WHOLE_BUDGET.lock().unwrap_or_else(|e| e.into_inner())
}

fn server() -> (Server, SocketAddr) {
    let mut srv = Server::start(&["--listen", "127.0.0.1:0"]);
    let addr = listen_addr(&srv.wait_for("listening on"));
    (srv, addr)
}

/// A connection the server has taken and answered on.
fn honest(addr: SocketAddr) -> H2 {
    let mut h2 = H2::open(addr);
    assert!(h2.settled(LONG), "the server sent no SETTINGS");
    assert!(h2.answers("/healthz", LONG), "an honest request");
    h2
}

fn ends_clean(srv: Server) {
    let (code, lines) = srv.terminate();
    assert_eq!(code, 0, "{lines:#?}");
    assert!(!lines.iter().any(|l| l.contains("panicked")), "{lines:#?}");
}

#[test]
fn the_engine_route_reports_every_limit_the_binary_runs_with() {
    let (srv, addr) = server();
    let (status, _, body) = http(addr, "GET", "/v1/engine", "");
    assert_eq!(status, "HTTP/1.1 200 OK");
    let info: serde_json::Value = serde_json::from_str(&body).unwrap();
    let limits = info["limits"].as_object().unwrap();
    // The one limit of TLS is not said by a server in clear text.
    let of_tls = |f: &LimitField| *f == LimitField::TlsHandshakeTimeout;
    assert!(!limits.contains_key(LimitField::TlsHandshakeTimeout.name()));
    for &field in LimitField::ALL.iter().filter(|f| !of_tls(f)) {
        assert_eq!(
            limits[field.name()],
            EdgeLimits::STATED.get(field),
            "{field:?}"
        );
    }
    let run = om_server::ServerConfig::default();
    let rest = [
        ("max_body_bytes", run.max_body_bytes as u64),
        ("max_prompt_tokens", run.max_prompt_tokens as u64),
        ("max_new_tokens", u64::from(run.max_new_tokens)),
        ("event_buffer", run.event_buffer as u64),
        ("drain_timeout_ms", run.drain_timeout.as_millis() as u64),
    ];
    for (name, value) in rest {
        assert_eq!(limits[name], value, "{name}");
    }
    assert_eq!(
        limits.len(),
        LimitField::ALL.len() - 1 + rest.len(),
        "{limits:?}"
    );
    ends_clean(srv);
}

/// Peak resident memory of the process, in KiB.
#[cfg(target_os = "linux")]
fn peak_kib(srv: &Server) -> u64 {
    let status = std::fs::read_to_string(format!("/proc/{}/status", srv.child.id())).unwrap();
    let line = status.lines().find(|l| l.starts_with("VmHWM:")).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}

/// Review R15, finding 1: a body of one-byte chunks. Each used to keep the read
/// buffer it was cut from, about forty bytes held for one.
#[cfg(target_os = "linux")]
#[test]
fn a_body_of_one_byte_chunks_costs_its_bytes() {
    let (srv, addr) = server();
    honest(addr);
    let before = peak_kib(&srv);
    let bytes = 512 * 1024;
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST /v1/generate HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Transfer-Encoding: chunked\r\n\r\n"
    )
    .unwrap();
    s.write_all("1\r\n \r\n".repeat(bytes).as_bytes()).unwrap();
    s.write_all(b"0\r\n\r\n").unwrap();
    let text = answer(&mut s, 60 * SECOND).expect("an answer");
    assert!(text.starts_with("HTTP/1.1 400 "), "{text}");
    let grew = peak_kib(&srv) - before;
    assert!(grew < 8 * 1024, "{grew} KiB for a body of 512");
    ends_clean(srv);
}

/// A relay holds the bytes of a body until its upstream has answered, and so
/// it holds their share.
#[test]
fn a_relayed_body_keeps_its_share_until_the_upstream_answers() {
    let _whole = whole_budget();
    let upstream = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", upstream.local_addr().unwrap());
    let dir = std::env::temp_dir().join(format!("om-limits-relay-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut srv = Server::start(&[
        "relay",
        "--listen",
        "127.0.0.1:0",
        "--upstream-url",
        &url,
        "--upstream-model",
        "m",
        "--context-window",
        "4096",
        "--run-dir",
        dir.to_str().unwrap(),
    ]);
    let addr = listen_addr(&srv.wait_for("listening on"));
    let ask = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    let post = |len: usize| {
        let mut s = TcpStream::connect(addr).unwrap();
        write!(
            s,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: \
             application/json\r\nContent-Length: {len}\r\n\r\n{ask}{}",
            " ".repeat(len - ask.len())
        )
        .unwrap();
        s
    };
    let body = 8 * 1024 * 1024;
    let most = EdgeLimits::STATED.body_budget_bytes as usize / body;
    let _held: Vec<_> = (0..most).map(|_| post(body)).collect();
    // Each is with the upstream, which says nothing.
    upstream.set_nonblocking(true).unwrap();
    let (mut calls, until) = (Vec::new(), Instant::now() + LONG);
    while calls.len() < most {
        match upstream.accept() {
            Ok(call) => calls.push(call),
            Err(_) => std::thread::sleep(Duration::from_millis(10)),
        }
        assert!(Instant::now() < until, "{} calls reached it", calls.len());
    }
    let text = answer(&mut post(ask.len()), LONG).expect("an answer");
    assert!(text.starts_with("HTTP/1.1 429 "), "{text}");
    assert!(text.contains("bodies_full"), "{text}");
    drop(srv);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Rapid Reset (CVE-2023-44487): a request opened and taken back, 20,000
/// times. The server may end the connection; the attacker comes back.
#[cfg(target_os = "linux")]
#[test]
fn a_reset_flood_leaves_memory_bounded_and_others_answered() {
    let (srv, addr) = server();
    let mut control = honest(addr);
    let before = peak_kib(&srv);
    let head = block("GET", "/healthz", &[]);
    let (mut attack, mut ended) = (honest(addr), 0);
    for i in 0..20_000 {
        let id = attack.stream();
        let sent = attack
            .frame(HEADERS, END_STREAM | END_HEADERS, id, &head)
            .and_then(|()| attack.frame(RST_STREAM, 0, id, &8u32.to_be_bytes()));
        if sent.is_err() || attack.ended() {
            ended += 1;
            attack = honest(addr);
        }
        if i % 2_000 == 0 {
            assert!(control.answers("/healthz", SECOND), "after {i} pairs");
        }
    }
    assert!(control.answers("/healthz", SECOND));
    let grown = peak_kib(&srv) - before;
    assert!(grown <= 32 * 1024, "{grown} KiB, {ended} connections ended");
    eprintln!("20,000 pairs: {grown} KiB more at the peak, {ended} connections ended");
    // This client answers no PING, so a drain would wait for it to the end.
    drop((control, attack));
    ends_clean(srv);
}

/// Sends `shape` up to `most` times and says after how many the server had
/// ended the connection.
fn ended_after(
    h2: &mut H2,
    most: u32,
    mut shape: impl FnMut(&mut H2) -> std::io::Result<()>,
) -> u32 {
    for n in 1..=most {
        if shape(h2).is_err() || h2.ended() {
            return n;
        }
        // The answer crosses the loopback in far less; without this the
        // count is of what the socket's buffers hold.
        std::thread::sleep(Duration::from_micros(300));
    }
    u32::MAX
}

/// A header block that never ends (the CONTINUATION flood of 2024).
#[test]
fn a_header_block_that_never_ends_is_ended_by_the_server() {
    let (srv, addr) = server();
    let mut h2 = honest(addr);
    let id = h2.stream();
    h2.frame(HEADERS, END_STREAM, id, &block("GET", "/healthz", &[]))
        .unwrap();
    let n = ended_after(&mut h2, 1_000, |h2| h2.frame(CONTINUATION, 0, id, &[]));
    assert!(n <= 64, "{n}");
    assert!(honest(addr).answers("/healthz", SECOND));
    ends_clean(srv);
}

/// Frames that make the server reset the stream itself (MadeYouReset,
/// CVE-2025-8671), here a window raised past 2^31 - 1: the resets are counted,
/// and the count is ours.
#[test]
fn frames_that_force_resets_end_the_connection_at_the_stated_count() {
    let (srv, addr) = server();
    let mut h2 = honest(addr);
    let head = block("POST", "/v1/generate", &[]);
    let n = ended_after(&mut h2, 1_000, |h2| {
        let id = h2.stream();
        h2.frame(HEADERS, END_HEADERS, id, &head)?;
        h2.frame(WINDOW_UPDATE, 0, id, &0x7fff_ffffu32.to_be_bytes())
    });
    let stated = EdgeLimits::STATED.h2_max_local_error_resets;
    assert!((stated..=stated + 64).contains(&n), "{n}, stated {stated}");
    ends_clean(srv);
}

#[test]
fn a_header_list_over_the_limit_gets_no_answer_but_a_refusal() {
    let (srv, addr) = server();
    for (bytes, taken) in [(8 * 1024, true), (64 * 1024, false), (1 << 20, false)] {
        let mut h2 = honest(addr);
        let id = h2.stream();
        let value = "a".repeat(4_000);
        let fields: Vec<_> = (0..bytes / 4_000)
            .map(|_| ("x-filler", value.as_str()))
            .collect();
        let block = block("GET", "/healthz", &fields);
        let mut parts = block.chunks(16_384).peekable();
        let first = parts.next().unwrap();
        let last = |more: bool| if more { 0 } else { END_HEADERS };
        let mut sent = h2.frame(
            HEADERS,
            END_STREAM | last(parts.peek().is_some()),
            id,
            first,
        );
        while let (Ok(()), Some(p)) = (&sent, parts.next()) {
            sent = h2.frame(CONTINUATION, last(parts.peek().is_some()), id, p);
        }
        let until = Instant::now() + 2 * SECOND;
        let mut ok = false;
        while let Some(f) = h2.read(until) {
            if f.kind == HEADERS && f.stream == id {
                ok = is_200(&f.payload);
                break;
            }
        }
        assert_eq!(ok, taken, "{bytes} bytes of header fields");
    }
    ends_clean(srv);
}

#[test]
fn a_connection_over_the_cap_waits_and_is_served_when_one_ends() {
    let (srv, addr) = server();
    let cap = EdgeLimits::STATED.max_connections;
    let mut held: Vec<H2> = (0..cap).map(|_| honest(addr)).collect();
    let mut late = H2::open(addr);
    assert!(!late.settled(SECOND), "taken over the cap");
    // Those inside are still served while it waits.
    assert!(held[0].answers("/healthz", SECOND));
    held.pop();
    assert!(late.settled(LONG), "not taken when a place came free");
    assert!(late.answers("/healthz", LONG));
    drop((held, late));
    ends_clean(srv);
}

/// A request head that declares `declared` body bytes, and `sent` of them.
fn half_a_post(addr: SocketAddr, declared: usize, sent: usize) -> TcpStream {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST /v1/generate HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Content-Length: {declared}\r\n\r\n{}",
        " ".repeat(sent)
    )
    .unwrap();
    s
}

/// The status line and what stands after the head, read to `wait`.
fn answer(s: &mut TcpStream, wait: Duration) -> Option<String> {
    s.set_read_timeout(Some(wait)).unwrap();
    let mut buf = vec![0; 4096];
    // A signal that comes while this waits is no answer.
    let n = loop {
        match s.read(&mut buf) {
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            n => break n.unwrap_or(0),
        }
    };
    (n > 0).then(|| String::from_utf8_lossy(&buf[..n]).into_owned())
}

/// Thirty seconds of waiting: a leg of the system gate, whose job runs beside the
/// gate job when this crate, `om-sched` or `om-drive` changes and in every full run
/// (ONE_MIND.md §3.3.1, Result 14). In every run that tests this crate `limits`
/// holds a body to the time of its own field, and the first test here reads the
/// 30 s off the binary.
#[test]
#[ignore = "waits out the stated 30 s: a leg of scripts/ci/system_gate.sh"]
fn a_body_that_stalls_is_answered_408_at_the_deadline() {
    let (srv, addr) = server();
    let began = Instant::now();
    let mut s = half_a_post(addr, 1024, 10);
    let text = answer(&mut s, Duration::from_secs(40)).expect("an answer");
    let took = began.elapsed();
    assert!(text.starts_with("HTTP/1.1 408 "), "{text}");
    assert!(text.contains("body_timeout"), "{text}");
    let stated = EdgeLimits::STATED.body_read_timeout;
    assert!(took >= stated && took < stated + 5 * SECOND, "{took:?}");
    ends_clean(srv);
}

#[test]
fn bodies_over_the_budget_are_refused_before_a_byte_is_read_and_the_budget_comes_back() {
    let _whole = whole_budget();
    let (srv, addr) = server();
    let body = 8 * 1024 * 1024;
    let most = EdgeLimits::STATED.body_budget_bytes as usize / body;
    let mut held: Vec<_> = (0..most)
        .map(|_| half_a_post(addr, body, body - 1))
        .collect();
    // The heads are read at once; an answer inside a second would be a refusal.
    for s in &mut held {
        assert_eq!(answer(s, Duration::from_millis(50)), None);
    }
    // They are read as they come: until the last of them is, there is room.
    let until = Instant::now() + LONG;
    let text = loop {
        if let Some(text) = answer(&mut half_a_post(addr, 1, 0), SECOND) {
            break text;
        }
        assert!(Instant::now() < until, "the bodies were never held");
    };
    assert!(text.starts_with("HTTP/1.1 429 "), "{text}");
    assert!(text.contains("bodies_full"), "{text}");
    assert!(text.to_lowercase().contains("retry-after"), "{text}");
    // A route with no body is not touched by it.
    assert_eq!(http(addr, "GET", "/healthz", "").0, "HTTP/1.1 200 OK");
    // One client leaves: its share can be asked for again.
    held.pop();
    let until = Instant::now() + LONG;
    loop {
        let text = answer(&mut half_a_post(addr, 2, 2), LONG).expect("an answer");
        if !text.starts_with("HTTP/1.1 429 ") {
            break;
        }
        assert!(Instant::now() < until, "{text}");
        std::thread::sleep(Duration::from_millis(20));
    }
    drop(held);
    ends_clean(srv);
}

#[test]
fn an_upgrade_to_h2c_is_answered_as_http1() {
    let (srv, addr) = server();
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "GET /healthz HTTP/1.1\r\nHost: {addr}\r\nConnection: Upgrade, HTTP2-Settings\r\n\
         Upgrade: h2c\r\nHTTP2-Settings: AAMAAABkAAQAAP__\r\n\r\n"
    )
    .unwrap();
    let text = answer(&mut s, LONG).expect("an answer");
    assert!(text.starts_with("HTTP/1.1 200 "), "{text}");
    drop(s);
    ends_clean(srv);
}
