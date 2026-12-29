//! The Streamable HTTP client (packet MCP-HTTP, contract rules C32 and C33)
//! against a real server over loopback TCP: the bridge example in front of
//! the stdio test server, so every tool and fault mode is that server's and
//! the HTTP side is a real socket. The run against the official TypeScript
//! SDK's server is `evidence/harness/mcp-http/`.
//!
//! Provenance: written in this repository (2026-12-24).
//!
//! Where the bridge cannot say what a case needs, `Scripted` answers in
//! process.

use super::common::*;
use om_harness::{CallLimits, ToolExecutor, ToolTransport, TransportReply};
use om_harness_mcp::{HttpAnswer, HttpPost, McpClient, McpHttpConfig, PostFault};
use om_hosted::endpoint::Endpoint;
use om_hosted::http::{Client, Fault};
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The edge's own client, plain loopback.
struct Plain(Client);

impl Plain {
    fn new(url: &str) -> Plain {
        let ep = Endpoint::parse(url, "--mcp-url").unwrap();
        Plain(Client::new(ep, None, Duration::from_secs(5), None).unwrap())
    }
}

impl HttpPost for Plain {
    fn post(
        &mut self,
        headers: &[(&str, &str)],
        body: &[u8],
        max_body: usize,
        timeout: Duration,
    ) -> Result<HttpAnswer, PostFault> {
        match self
            .0
            .try_exchange("POST", "", headers, Some(body), max_body, timeout)
        {
            Ok(r) => Ok(HttpAnswer {
                status: r.status,
                headers: r.headers,
                body: r.body,
            }),
            Err(e) if e.fault == Fault::TooLarge => Err(PostFault::TooLarge(e.text)),
            Err(e) => Err(PostFault::Failed(e.text)),
        }
    }
    fn delete(&mut self, headers: &[(&str, &str)], timeout: Duration) -> Result<u16, PostFault> {
        self.0
            .try_exchange("DELETE", "", headers, None, 4096, timeout)
            .map(|r| r.status)
            .map_err(|e| PostFault::Failed(e.text))
    }
}

struct Bridge {
    child: Child,
    url: String,
    log: std::path::PathBuf,
    _dir: TempDir,
}

impl Drop for Bridge {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn bridge(http: &[&str], server: &[&str]) -> Bridge {
    let dir = TempDir::new("mcp-http");
    let port_file = dir.path().join("port");
    let log = dir.path().join("requests.log");
    let child = Command::new(http_server_path())
        .args(http)
        .arg("--port-file")
        .arg(&port_file)
        .arg("--log")
        .arg(&log)
        .arg("--")
        .arg(server_path())
        .args(server)
        .spawn()
        .unwrap();
    let start = Instant::now();
    let port = loop {
        if let Ok(p) = std::fs::read_to_string(&port_file) {
            break p;
        }
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "the bridge did not start"
        );
        std::thread::sleep(Duration::from_millis(5));
    };
    Bridge {
        child,
        url: format!("http://127.0.0.1:{port}/mcp"),
        log,
        _dir: dir,
    }
}

fn connect(b: &Bridge) -> Result<McpClient, om_ir::OmError> {
    McpClient::connect_http(
        McpHttpConfig::new(b.url.clone()),
        Box::new(Plain::new(&b.url)),
    )
}

fn limits() -> CallLimits {
    CallLimits {
        wall_millis: 5_000,
        max_output_bytes: 1 << 16,
    }
}

fn echo(client: &mut McpClient, text: &str) -> Result<TransportReply, om_ir::OmError> {
    let id = client.tool_id_of("echo").unwrap();
    client.call(
        &id,
        format!("{{\"text\":\"{text}\"}}").as_bytes(),
        &limits(),
    )
}

/// JSON and SSE answers give the same client: the same tools, the same
/// identity, the same result bytes; the stdio server behind them gives the
/// same tool ids, so a grant names one tool whichever way it is reached.
#[test]
fn json_and_sse_answers_give_the_same_client() {
    let mut seen = Vec::new();
    for mode in [&[][..], &["--sse"][..]] {
        let b = bridge(mode, &[]);
        let mut c = connect(&b).unwrap();
        assert_eq!(c.protocol_version(), "2025-11-25");
        let r = echo(&mut c, "hi").unwrap();
        let TransportReply::Returned(bytes) = r else {
            panic!("{r:?}")
        };
        assert!(String::from_utf8_lossy(&bytes).contains("hi"));
        seen.push((
            c.identity(),
            c.tools_digest(),
            bytes,
            c.listed_tools().to_vec(),
        ));
        drop(c);
        let log = std::fs::read_to_string(&b.log).unwrap();
        let lines: Vec<&str> = log.lines().collect();
        assert!(
            lines[0].starts_with("POST initialize sid=- proto=-"),
            "{log}"
        );
        for l in &lines[1..lines.len() - 1] {
            assert!(
                l.contains("sid=bridge-") && l.contains("proto=2025-11-25"),
                "{l}"
            );
            assert!(
                l.ends_with("accept=application/json, text/event-stream"),
                "{l}"
            );
        }
        assert!(
            lines.last().unwrap().starts_with("DELETE  sid=bridge-"),
            "{log}"
        );
    }
    assert_eq!(seen[0].2, seen[1].2);
    let stdio = McpClient::start(stdio_config(&[])).unwrap();
    assert_eq!(stdio.listed_tools(), &seen[0].3[..]);
    assert_ne!(stdio.identity(), seen[0].0);
}

fn stdio_config(args: &[&str]) -> om_harness_mcp::McpConfig {
    let path = server_path();
    let sha = om_harness_mcp::file_sha256(&path).unwrap();
    let mut c = om_harness_mcp::McpConfig::new(path, sha, std::env::temp_dir());
    c.args = args.iter().map(|s| s.to_string()).collect();
    c
}

/// A notification in the stream before the answer is passed over; a
/// tool's `isError` is a failed call, as on stdio.
#[test]
fn notifications_pass_and_errors_are_failed_calls() {
    let b = bridge(&["--sse"], &["--mode", "notify"]);
    let mut c = connect(&b).unwrap();
    assert!(matches!(
        echo(&mut c, "x").unwrap(),
        TransportReply::Returned(_)
    ));
    let b = bridge(&[], &["--mode", "is-error"]);
    let mut c = connect(&b).unwrap();
    assert!(matches!(
        echo(&mut c, "x").unwrap(),
        TransportReply::Failed(_)
    ));
}

/// The stdio rules hold in a stream: a response to another id, a second
/// response, a changed tool list and garbage end the session with words that
/// name what was seen, and every later call is refused.
#[test]
fn stream_faults_end_the_session() {
    for (mode, words) in [
        ("wrong-id", "an id that is not the outstanding request"),
        ("two-responses", "a second response after the answer"),
        ("list-changed", "tool list changed"),
        ("garbage", "not an acceptable JSON-RPC message"),
    ] {
        let b = bridge(&["--sse"], &["--mode", mode]);
        let mut c = connect(&b).unwrap();
        let e = echo(&mut c, "x").unwrap_err().to_string();
        assert!(e.contains(words), "{mode}: {e}");
        assert!(e.contains(&b.url), "{mode}: {e}");
        let again = echo(&mut c, "x").unwrap_err().to_string();
        assert!(again.contains("has ended and is not restarted"), "{again}");
    }
}

/// A server that forgets the session (404 after the id) ends it: no
/// restart, as on stdio, and the refusal says the session expired.
#[test]
fn an_expired_session_is_not_restarted() {
    let b = bridge(&["--expire-after", "3"], &[]);
    let mut c = connect(&b).unwrap();
    // `notifications/initialized` and tools/list were 1 and 2; the first
    // call is 3.
    assert!(matches!(
        echo(&mut c, "a").unwrap(),
        TransportReply::Returned(_)
    ));
    let e = echo(&mut c, "b").unwrap_err().to_string();
    assert!(
        e.contains("session expired (404 after a session id)"),
        "{e}"
    );
    assert!(e.contains("status=404"), "{e}");
}

/// The call's output bound and deadline are the call's: an answer past the
/// bound is an output overrun, a server that never answers is a timeout.
#[test]
fn bound_and_deadline_are_the_calls() {
    let b = bridge(&[], &["--mode", "big", "--oversize", "200000"]);
    let mut c = connect(&b).unwrap();
    assert!(matches!(
        echo(&mut c, "x").unwrap(),
        TransportReply::OutputLimit
    ));
    let b = bridge(&[], &[]);
    let mut c = connect(&b).unwrap();
    let id = c.tool_id_of("sleep").unwrap();
    let short = CallLimits {
        wall_millis: 200,
        max_output_bytes: 1 << 16,
    };
    let started = Instant::now();
    let r = c.call(&id, b"{\"ms\":3000}", &short).unwrap();
    assert!(matches!(r, TransportReply::TimedOut), "{r:?}");
    assert!(started.elapsed() < Duration::from_millis(2000));
}

/// The executor wraps an HTTP client as it does a stdio one, and a URL the
/// egress rule refuses never reaches the poster.
#[test]
fn the_executor_takes_it_and_refused_urls_are_not_asked() {
    let b = bridge(&[], &[]);
    let c = connect(&b).unwrap();
    let tools = c.tools();
    let ex = ToolExecutor::new(c).unwrap();
    assert_ne!(
        om_harness::Executor::identity(&ex),
        om_harness::ir::harness::Digest32::ZERO
    );
    assert_eq!(tools.len(), 7);
    for bad in [
        "http://127.0.0.1:9/a/../mcp",
        "http://127.0.0.1:9/mcp?k=v",
        "http://127.0.0.1:9/a;b",
    ] {
        let e = McpClient::connect_http(
            McpHttpConfig::new(bad),
            Box::new(Plain::new("http://127.0.0.1:9")),
        )
        .err()
        .unwrap()
        .to_string();
        assert!(e.contains("the MCP server URL is refused"), "{bad}: {e}");
    }
}

/// A server whose answer to `initialize` names a session id the client may
/// not echo: every answer carries that header.
struct BadSession(String);

impl HttpPost for BadSession {
    fn post(
        &mut self,
        _: &[(&str, &str)],
        _: &[u8],
        _: usize,
        _: Duration,
    ) -> Result<HttpAnswer, PostFault> {
        Ok(HttpAnswer {
            status: 200,
            headers: vec![
                ("mcp-session-id".to_string(), self.0.clone()),
                ("content-type".to_string(), "application/json".to_string()),
            ],
            body: br#"{"jsonrpc":"2.0","id":0,"result":{}}"#.to_vec(),
        })
    }
    fn delete(&mut self, _: &[(&str, &str)], _: Duration) -> Result<u16, PostFault> {
        Ok(200)
    }
}

/// The session id is echoed in every later request's headers, so one that
/// is empty, past 256 bytes or holds a byte that is not visible ASCII (a
/// space, CR LF) is refused at the handshake, and one of 256 is not refused
/// for its id (night review 2026-12-25: the rule had no test).
#[test]
fn a_session_id_the_client_may_not_echo_is_refused() {
    let url = "http://127.0.0.1:9/mcp";
    for bad in [
        String::new(),
        "x".repeat(257),
        "a b".to_string(),
        "a\r\nx-injected: 1".to_string(),
    ] {
        let e = McpClient::connect_http(McpHttpConfig::new(url), Box::new(BadSession(bad.clone())))
            .err()
            .unwrap_or_else(|| panic!("{bad:?} connected"))
            .to_string();
        assert!(e.contains("session id is not 1 to 256"), "{bad:?}: {e}");
    }
    let e = McpClient::connect_http(
        McpHttpConfig::new(url),
        Box::new(BadSession("x".repeat(256))),
    )
    .err()
    .map(|e| e.to_string())
    .unwrap_or_default();
    assert!(!e.contains("session id is not 1 to 256"), "{e}");
}

/// Takes every answer from the bridge and keeps a notification waiting for as
/// long as it was given.
struct SlowNotification(Plain);

impl HttpPost for SlowNotification {
    fn post(
        &mut self,
        headers: &[(&str, &str)],
        body: &[u8],
        max_body: usize,
        timeout: Duration,
    ) -> Result<HttpAnswer, PostFault> {
        if String::from_utf8_lossy(body).contains("notifications/initialized") {
            std::thread::sleep(timeout);
            return Err(PostFault::Failed("timed out".to_string()));
        }
        self.0.post(headers, body, max_body, timeout)
    }
    fn delete(&mut self, headers: &[(&str, &str)], timeout: Duration) -> Result<u16, PostFault> {
        self.0.delete(headers, timeout)
    }
}

/// Audit MCP-3: the notification is inside the handshake's deadline.
#[test]
fn a_notification_does_not_outlast_the_handshake_deadline() {
    let b = bridge(&[], &[]);
    let mut config = McpHttpConfig::new(b.url.clone());
    config.startup_millis = 1_000;
    let started = Instant::now();
    let e = McpClient::connect_http(config, Box::new(SlowNotification(Plain::new(&b.url))))
        .err()
        .expect("refused")
        .to_string();
    assert!(e.contains("did not take a notification in time"), "{e}");
    let took = started.elapsed();
    assert!(took < Duration::from_secs(4), "{took:?}");
}

/// Audit MCP-5: this crate has the loopback rule of `om-hosted`'s endpoint
/// again, to stay free of TLS. Both are asked the same hosts.
#[test]
fn the_egress_rule_and_the_endpoint_rule_agree_on_hosts() {
    for authority in [
        "127.0.0.1",
        "127.0.0.1:8080",
        "127.3.4.5:1",
        "[::1]",
        "[::1]:9",
        "localhost:9",
        "LOCALHOST",
        "[::2]:9",
        "[::1]x",
        "[::1",
        "::1",
        "::1:9",
        "10.0.0.2:8080",
        "0.0.0.0:80",
        "example.com",
        "localhost.example.com",
        "127.0.0.1.example.com",
        "127.1",
        "127.0.0.1:99999",
        "127.0.0.1:x",
        "127.0.0.1:",
    ] {
        let url = format!("http://{authority}/mcp");
        assert_eq!(
            om_harness_mcp::check_url(&url).is_ok(),
            Endpoint::parse(&url, "--mcp-url").is_ok(),
            "{authority}"
        );
    }
    // Where they differ. The edge asks both, so the stricter one holds.
    let anywhere = "http://127.0.0.1:0/mcp";
    assert!(om_harness_mcp::check_url(anywhere).is_ok());
    assert!(Endpoint::parse(anywhere, "--mcp-url").is_err());
}

type Answered = Result<HttpAnswer, PostFault>;
type Over = Box<dyn FnMut(&str, i64) -> Option<Answered> + Send>;

/// What was posted: the headers and the body bound.
type Posts = Arc<Mutex<Vec<(Vec<(String, String)>, usize)>>>;

/// A server in process: `over` answers a method its own way, and every other
/// request gets the honest answer for one tool `t`.
struct Scripted {
    over: Over,
    posts: Posts,
}

fn status(status: u16, body: &str) -> Answered {
    Ok(HttpAnswer {
        status,
        headers: vec![("content-type".to_string(), "application/json".to_string())],
        body: body.as_bytes().to_vec(),
    })
}

fn result_of(id: i64, result: &str) -> String {
    format!(r#"{{"jsonrpc":"2.0","id":{id},"result":{result}}}"#)
}

fn init_result(name: &str, capabilities: &str) -> String {
    format!(
        r#"{{"protocolVersion":"2025-11-25","capabilities":{capabilities},"serverInfo":{{"name":"{name}","version":"1"}}}}"#
    )
}

const TOOLS: &str = r#"{"tools":[{"name":"t","inputSchema":{"type":"object"}}]}"#;
const CALLED: &str = r#"{"content":[]}"#;

fn honest(method: &str, id: i64) -> Answered {
    match method {
        "initialize" => status(200, &result_of(id, &init_result("s", r#"{"tools":{}}"#))),
        "notifications/initialized" => status(202, ""),
        "tools/list" => status(200, &result_of(id, TOOLS)),
        _ => status(200, &result_of(id, CALLED)),
    }
}

impl HttpPost for Scripted {
    fn post(
        &mut self,
        headers: &[(&str, &str)],
        body: &[u8],
        max_body: usize,
        _: Duration,
    ) -> Answered {
        let message: serde_json::Value = serde_json::from_slice(body).unwrap();
        let method = message["method"].as_str().unwrap();
        let id = message["id"].as_i64().unwrap_or(0);
        let headers = headers
            .iter()
            .map(|(n, v)| (n.to_string(), v.to_string()))
            .collect();
        self.posts.lock().unwrap().push((headers, max_body));
        (self.over)(method, id).unwrap_or_else(|| honest(method, id))
    }
    fn delete(&mut self, _: &[(&str, &str)], _: Duration) -> Result<u16, PostFault> {
        Ok(204)
    }
}

fn scripted_with(
    config: McpHttpConfig,
    over: impl FnMut(&str, i64) -> Option<Answered> + Send + 'static,
) -> (Result<McpClient, om_ir::OmError>, Posts) {
    let posts = Posts::default();
    let poster = Scripted {
        over: Box::new(over),
        posts: Arc::clone(&posts),
    };
    (McpClient::connect_http(config, Box::new(poster)), posts)
}

fn here() -> McpHttpConfig {
    McpHttpConfig::new("http://127.0.0.1:9/mcp")
}

fn scripted(
    over: impl FnMut(&str, i64) -> Option<Answered> + Send + 'static,
) -> (Result<McpClient, om_ir::OmError>, Posts) {
    scripted_with(here(), over)
}

/// `over` for one method, the same answer whatever the id.
fn only(
    at: &'static str,
    answer: impl Fn(i64) -> Answered + Send + 'static,
) -> impl FnMut(&str, i64) -> Option<Answered> + Send + 'static {
    move |method, id| (method == at).then(|| answer(id))
}

fn refusal(over: impl FnMut(&str, i64) -> Option<Answered> + Send + 'static) -> String {
    message(scripted(over).0.err().expect("refused"))
}

fn call_t(c: &mut McpClient, output: u64) -> Result<TransportReply, om_ir::OmError> {
    let id = c.tool_id_of("t").unwrap();
    c.call(&id, b"{}", &limits_of(output))
}

fn limits_of(output: u64) -> CallLimits {
    CallLimits {
        wall_millis: 20_000,
        max_output_bytes: output,
    }
}

#[test]
fn an_error_status_is_told_from_an_expired_session_and_from_other_statuses() {
    let expired = "session expired";
    // No session id was given, so a 404 is not an expired one.
    let e = refusal(only("initialize", |_| status(404, "")));
    assert!(
        e.contains("with an error status") && !e.contains(expired),
        "{e}"
    );
    let with_session = |method: &str, id| {
        let mut answer = honest(method, id);
        if method == "initialize" {
            let a = answer.as_mut().unwrap();
            a.headers
                .push(("mcp-session-id".to_string(), "s1".to_string()));
        }
        (method == "tools/list")
            .then(|| status(500, ""))
            .or(Some(answer))
    };
    let e = refusal(with_session);
    assert!(
        e.contains("with an error status") && !e.contains(expired),
        "{e}"
    );

    let note = |code: u16, body: &'static str| {
        scripted(only("notifications/initialized", move |_| {
            status(code, body)
        }))
        .0
    };
    for (code, body) in [(200, ""), (204, "")] {
        assert!(note(code, body).is_ok(), "{code}");
    }
    for (code, body, words) in [
        (400, "", "with an error status"),
        (302, "", "neither 202 nor an empty 200/204"),
        (200, "x", "neither 202 nor an empty 200/204"),
    ] {
        let e = message(note(code, body).err().expect("refused"));
        assert!(e.contains(words), "{code}: {e}");
    }
}

/// An offset counts the bodies of every earlier exchange, a notification's
/// included, and the event's place in its own body.
#[test]
fn an_offset_is_counted_over_all_the_bodies() {
    let before = "data: {\"jsonrpc\":\"2.0\",\"method\":\"n\"}\n\n";
    let e = refusal(move |method, _| match method {
        "notifications/initialized" => Some(status(202, "abc")),
        "tools/list" => Some(Ok(HttpAnswer {
            status: 200,
            headers: vec![("content-type".to_string(), "text/event-stream".to_string())],
            body: format!("{before}data: nonsense\n\n").into_bytes(),
        })),
        _ => None,
    });
    let first = result_of(1, &init_result("s", r#"{"tools":{}}"#)).len();
    let at = first + "abc".len() + before.len();
    assert!(e.contains(&format!("stream_offset={at},")), "{e}");
}

/// Only the answer to `initialize` names the session and the revision.
#[test]
fn a_later_answer_names_neither_a_session_nor_a_revision() {
    let over = |method: &str, id| {
        (method == "tools/list").then(|| {
            let mut list = TOOLS.to_string();
            list.insert_str(1, r#""protocolVersion":"2025-06-18","#);
            let mut a = status(200, &result_of(id, &list)).unwrap();
            a.headers
                .push(("mcp-session-id".to_string(), "late".to_string()));
            Ok(a)
        })
    };
    let (client, posts) = scripted(over);
    call_t(&mut client.unwrap(), 1 << 16).unwrap();
    let posts = posts.lock().unwrap();
    let headers = &posts.last().unwrap().0;
    assert!(
        headers.contains(&("mcp-protocol-version".to_string(), "2025-11-25".to_string())),
        "{headers:?}"
    );
    assert!(
        headers.iter().all(|(n, _)| n != "mcp-session-id"),
        "{headers:?}"
    );
}

#[test]
fn the_body_bound_is_the_calls_bound_with_room_for_framing() {
    let (client, posts) = scripted(|_, _| None);
    let mut c = client.unwrap();
    assert!(c.ended().is_none());
    for (output, max_body) in [(100, 100 + 64 * 1024), (1 << 40, 1 << 20)] {
        call_t(&mut c, output).unwrap();
        assert_eq!(posts.lock().unwrap().last().unwrap().1, max_body);
    }
    let len = CALLED.len() as u64;
    assert!(matches!(
        call_t(&mut c, len).unwrap(),
        TransportReply::Returned(_)
    ));
    assert!(matches!(
        call_t(&mut c, len - 1).unwrap(),
        TransportReply::OutputLimit
    ));
}

/// A body past the transport's bound: the call's overrun, after which the
/// session is over, and in the handshake a refusal.
#[test]
fn a_body_past_its_bound_ends_the_session() {
    let large = |_| Err(PostFault::TooLarge("too large".to_string()));
    let e = refusal(only("initialize", large));
    assert!(e.contains("passed the message bound"), "{e}");
    let mut c = scripted(only("tools/call", large)).0.unwrap();
    assert!(matches!(
        call_t(&mut c, 100).unwrap(),
        TransportReply::OutputLimit
    ));
    assert_eq!(c.ended(), Some("the reply passed the output bound"));
    let e = message(call_t(&mut c, 100).unwrap_err());
    assert!(e.contains("has ended and is not restarted"), "{e}");
}

#[test]
fn the_http_bounds_hold_at_their_limits() {
    const MIN_LINE_BYTES: usize = 1024;
    const MAX_LINE_BYTES: usize = 1 << 30;
    const MAX_STARTUP_MILLIS: u64 = 3_600_000;
    let with = |bytes, millis| {
        let mut config = here();
        config.max_message_bytes = bytes;
        config.startup_millis = millis;
        scripted_with(config, |_, _| None).0.map(drop)
    };
    assert!(with(MIN_LINE_BYTES, MAX_STARTUP_MILLIS).is_ok());
    assert!(with(MAX_LINE_BYTES, 10_000).is_ok());
    for (bytes, millis, words) in [
        (MIN_LINE_BYTES - 1, 10_000, "max_message_bytes is outside"),
        (MAX_LINE_BYTES + 1, 10_000, "max_message_bytes is outside"),
        (MIN_LINE_BYTES, 0, "startup_millis is outside"),
        (
            MIN_LINE_BYTES,
            MAX_STARTUP_MILLIS + 1,
            "startup_millis is outside",
        ),
    ] {
        let e = message(with(bytes, millis).unwrap_err());
        assert!(e.contains(words), "{bytes} {millis}: {e}");
    }
}

/// Answers of the wrong shape, which the bridge's server does not give.
#[test]
fn answers_of_the_wrong_shape_are_refused_by_what_is_wrong() {
    let init = |name: &str, capabilities: &str| {
        let result = init_result(name, capabilities);
        scripted(only("initialize", move |id| {
            status(200, &result_of(id, &result))
        }))
        .0
    };
    let tools = r#"{"tools":{}}"#;
    let e = message(init("s", "1").err().expect("refused"));
    assert!(e.contains("has no capabilities object"), "{e}");
    assert!(init(&"n".repeat(256), tools).is_ok());
    for name in [String::new(), "n".repeat(257)] {
        let e = message(init(&name, tools).err().expect("refused"));
        assert!(e.contains("serverInfo.name is missing, empty"), "{e}");
    }
    let e = refusal(only("tools/list", |id| {
        status(200, &result_of(id, r#"{"tools":[],"nextCursor":""}"#))
    }));
    assert!(e.contains("nextCursor is empty or not a string"), "{e}");
    let mut c = scripted(only("tools/call", |id| {
        status(200, &result_of(id, r#"{"content":"x"}"#))
    }))
    .0
    .unwrap();
    let e = message(call_t(&mut c, 100).unwrap_err());
    assert!(e.contains("content is string and not an array"), "{e}");
}
