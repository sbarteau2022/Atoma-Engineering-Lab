//! `om-server relay`: an API model behind the HTTP edge (packet RELAY-1).
//!
//! Provenance: written in this repository, 2026-12-19, for the owner's ask
//! "an api model would run through the server and the harness"
//! (`evidence/review/relay-r22.txt`). No source file is carried.
//!
//! With a relay the server has no engine in the process. `POST
//! /v1/chat/completions` is forwarded to an OpenAI-compatible upstream
//! (`<base>/chat/completions`) and the upstream's status and body are answered
//! byte for byte, with its content type as the record holds it (a tab is a
//! space there, and a value that is not ASCII is left out). What the relay adds is the record: every
//! exchange is written under the run directory and chained before the client
//! is answered, so nothing is answered that is not recorded.
//!
//! - **Of the upstream's other headers** only those of [`PASSED_HEADERS`] go
//!   on, and only as the record holds them, so a replay gives what the live
//!   run gave. The rest is dropped: a header the record does not hold would
//!   be an answer nobody can check.
//! - **An answer the relay read and does not pass on is the fault
//!   `not_passed`** (502), and the record holds the upstream's status and
//!   which [`NotPassed`] it is: a redirect, which would send the client, with
//!   its request, past the record; 407, which is about a proxy the client
//!   does not see; a body in a coding, which the relay asks not to get and
//!   does not undo; and a 101, to an upgrade nobody asked for. The upstream
//!   would say the same again, so a client that asks again on a 5xx should
//!   not on the code `upstream_not_passed` (`om-loop` does not). An interim
//!   answer before the final one (100, 103) is read past and not recorded.
//! - A 401 of the upstream is passed with a challenge of the relay's own
//!   (`Bearer realm="upstream"`), so a client can tell it from a 401 of this
//!   server's gate.
//! - **Record** ([`Record`]): `exchanges/NNNNNN.request.json` (the client's
//!   bytes), `NNNNNN.forwarded.json` (what was sent upstream: the same object
//!   with `model` set to the upstream's id and a `lane` member, this server's
//!   own, checked and removed) and `NNNNNN.response.body`;
//!   `relay.log`, one tab-separated line per exchange, each ending in the
//!   chain digest `SHA-256("om-relay-v1" ‖ previous digest ‖ line)`;
//!   `relay.head`, the last digest in hex. Durations are not in the chain
//!   (they are not reproducible); they go to `timings.log`, and one that
//!   cannot be written is a warning.
//! - **A record that takes no more** (a part of a line that could not be cut
//!   off, a log changed by something else, or one near the most a file of a
//!   record may be): no further upstream call is made and `/healthz` answers
//!   503.
//! - **Replay** ([`Mode::Replay`]): the relay answers from an earlier record,
//!   found by the digest of the forwarded bytes, and calls nothing. Every
//!   recorded outcome is replayed, faults included: the k-th request with the
//!   same bytes gets the k-th outcome recorded for them, and past the end the
//!   last one stands. A request the record does not hold is a `replay_miss`,
//!   never a call; a request this build does not forward is refused as on a
//!   live relay, also when an earlier build forwarded it and the record holds
//!   it (a `stream` of 1, say). One recorded outcome has no answer to give: `client_gone`
//!   means the live client left with nothing, so the replay gives nothing
//!   either and holds the exchange until this client leaves (recorded again
//!   as `client_gone`) or the relay is stopped.
//! - **When an exchange ends**: on the upstream's answer, on the relay's time
//!   limit, when the client leaves (`client_gone`) or when the relay is told
//!   to stop (`shutdown`). In the last two the upstream connection is closed
//!   at once and the exchange is recorded then: a call that was made is in
//!   the record whether or not anyone waited for its answer.
//! - **Verify** ([`verify`]): re-reads a record, recomputes every file digest
//!   and the chain, and answers the head. The chain has no key and
//!   `relay.head` stands beside the log, so this finds damage and not a record
//!   written again whole: what `--replay` answers from is as good as the
//!   folder it reads. Only a sealed run proves the head.
//!
//! What it is not: the relay drafts nothing, caches nothing and schedules
//! nothing; the upstream runs on someone else's machine. It answers whole
//! replies only (a body that asks for a stream is refused, naming this), one
//! connection per exchange (it says `connection: close`), no retries (the
//! caller's policy decides those). It sends no `Via`: what goes upstream is a
//! request of the relay's own, with no header of the client's in it, and its
//! `user-agent` names the relay.
//! It is outside the model boundary, as the whole crate is: JSON stays here.

use crate::engine::RecordClosed;
use crate::record_file::{append_whole, read_regular, MAX_RECORD_BYTES};
use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::header::{
    HeaderValue, ACCEPT, ACCEPT_ENCODING, ALLOW, AUTHORIZATION, CONNECTION, CONTENT_ENCODING,
    CONTENT_TYPE, HOST, TRANSFER_ENCODING,
};
use hyper::{HeaderMap, Request, StatusCode};
use hyper_util::rt::TokioIo;
use om_ir::digest::hex;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;

/// The route of an exchange, after the upstream's base path.
const CHAT_PATH: &str = "/chat/completions";

/// The first bytes of every chain digest.
pub const CHAIN_TAG: &[u8] = b"om-relay-v1";

/// The largest upstream reply body the relay reads (a larger one is a fault).
pub const MAX_REPLY_BYTES: usize = 16 * 1024 * 1024;

/// The headers of an upstream answer that are recorded and passed on, each
/// with the name of its field in `relay.log`: when to ask again (429, 503),
/// and what a route takes (405).
pub const PASSED_HEADERS: [(&str, &str); 2] = [("retry-after", "retry_after"), ("allow", "allow")];

/// The longest value of such a header; a longer one is not passed.
pub const MAX_PASSED_HEADER_BYTES: usize = 256;

/// Where the upstream is: `http://host[:port][/path]` or `https://...`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpstreamUrl {
    pub tls: bool,
    pub host: String,
    pub port: u16,
    /// The path before `/chat/completions`, without a trailing slash.
    pub prefix: String,
}

impl UpstreamUrl {
    /// Reads a base URL. User info, a query and a fragment are refused: a
    /// credential belongs in `--api-key-env`, never in a URL that is logged.
    /// Such a URL is not said back either, since it may hold one.
    pub fn parse(s: &str) -> Result<UpstreamUrl, String> {
        if s.contains(['?', '#', '@']) {
            return Err(
                "(not shown): a query, a fragment or user info is not taken (a \
                 key goes in --api-key-env)"
                    .into(),
            );
        }
        let (tls, rest) = if let Some(r) = s.strip_prefix("https://") {
            (true, r)
        } else if let Some(r) = s.strip_prefix("http://") {
            (false, r)
        } else {
            return Err(format!(
                "{s}: need http://HOST[:PORT][/PATH] or https://..."
            ));
        };
        let (authority, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, ""),
        };
        let (host, port) = match authority.rsplit_once(':') {
            Some((h, p)) => (
                h,
                // Not said back: without a host after it, `user:key` reads as
                // a host and its port.
                p.parse::<u16>().map_err(|_| {
                    "(not shown): what follows the host's colon is no port, a number from 0 to \
                     65535"
                        .to_string()
                })?,
            ),
            None => (authority, if tls { 443 } else { 80 }),
        };
        let host_ok = !host.is_empty()
            && host
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-');
        if !host_ok {
            return Err("(not shown): the host is not a DNS name or an IPv4 address".into());
        }
        let prefix = path.trim_end_matches('/').to_string();
        // Read here as it will be sent, so that a path no request can carry
        // is refused at the start and not at each exchange. The library takes
        // more than a URL can hold, so the characters are looked at first.
        if !path_chars_ok(&prefix)
            || format!("{prefix}{CHAT_PATH}")
                .parse::<hyper::Uri>()
                .is_err()
        {
            return Err(format!(
                "{s:?}: the path holds a character a URL cannot (write it percent-encoded)"
            ));
        }
        Ok(UpstreamUrl {
            tls,
            host: host.to_ascii_lowercase(),
            port,
            prefix,
        })
    }

    /// The URL as written in logs and the record's header.
    pub fn display(&self) -> String {
        format!(
            "{}://{}:{}{}",
            if self.tls { "https" } else { "http" },
            self.host,
            self.port,
            self.prefix
        )
    }

    fn host_header(&self) -> String {
        let default = if self.tls { 443 } else { 80 };
        if self.port == default {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

/// The upstream's key (packet HARDEN-1): the bearer token the relay sends
/// with every forwarded request.
///
/// It has no `Display`, and its `Debug` prints that a key is held and never
/// the key, so no `{:?}` of a [`Mode`], a [`RelayConfig`] or anything that
/// holds one can put it in a log, a panic message or a test failure. The
/// value is read in three places, all through [`UpstreamKey::expose`]: the
/// one `Authorization` header of a forwarded request, the check in
/// [`Relay::open`] that a header can carry it, and the check at start that a
/// client's token is not this key.
#[derive(Clone, PartialEq, Eq)]
pub struct UpstreamKey(String);

impl UpstreamKey {
    pub fn new(value: String) -> UpstreamKey {
        UpstreamKey(value)
    }

    /// The key itself. Every caller is a place the key can leave from: keep
    /// them to the three the type's docs name.
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for UpstreamKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UpstreamKey(withheld)")
    }
}

/// Whether the relay calls the upstream or answers from a record.
#[derive(Clone, Debug)]
pub enum Mode {
    Live {
        url: UpstreamUrl,
        /// The bearer token, read once at start from the environment variable
        /// the operator named. Never written anywhere, and not printable.
        bearer: Option<UpstreamKey>,
        /// The whole exchange with the upstream, connect to last byte.
        timeout: Duration,
    },
    /// Answers recorded in `from`, by the digest of the forwarded bytes.
    Replay { from: PathBuf },
}

/// What `om-server relay` was asked for.
#[derive(Clone, Debug)]
pub struct RelayConfig {
    pub mode: Mode,
    /// The upstream's model id: the name `GET /v1/models` lists, the one a
    /// request may ask for, and the `model` of every forwarded body.
    pub model: String,
    /// The positions the operator states the upstream takes, prompt and reply
    /// together. `GET /v1/models` reports it, and a harness opens no run
    /// without one.
    pub context_window: u32,
    /// Where the record is written; new or empty.
    pub run_dir: PathBuf,
}

/// Whether `path` holds only what a URL's path can (RFC 3986, 3.3): the
/// slash, `pchar`, and `%` before two hex digits.
fn path_chars_ok(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.iter().enumerate().all(|(i, b)| match b {
        b'%' => bytes
            .get(i + 1..i + 3)
            .is_some_and(|two| two.iter().all(u8::is_ascii_hexdigit)),
        _ => b.is_ascii_alphanumeric() || b"/-._~!$&'()*+,;=:@".contains(b),
    })
}

/// One recorded upstream answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    pub status: u16,
    pub content_type: String,
    /// The upstream's values for [`PASSED_HEADERS`], by header name, in that
    /// order. Empty in a record made before they were kept.
    pub passed: Vec<(&'static str, String)>,
    pub body: Vec<u8>,
}

/// What kind of answer it was that the relay read and did not pass on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotPassed {
    /// 101, to an upgrade nobody asked for; in a record of an earlier build
    /// any status below 200, which is no final answer.
    Interim,
    /// A 3xx, 304 included: the relay asked for nothing it may have kept.
    Redirect,
    /// 407: about a proxy the client does not see.
    ProxyLogin,
    /// A `Content-Encoding` other than `identity`, on a body.
    ContentCoding,
    /// A `Transfer-Encoding` other than one `chunked`, on a body.
    TransferCoding,
}

impl NotPassed {
    const ALL: [NotPassed; 5] = [
        NotPassed::Interim,
        NotPassed::Redirect,
        NotPassed::ProxyLogin,
        NotPassed::ContentCoding,
        NotPassed::TransferCoding,
    ];

    /// The word in the log's field `not_passed`.
    pub fn word(self) -> &'static str {
        match self {
            NotPassed::Interim => "interim",
            NotPassed::Redirect => "redirect",
            NotPassed::ProxyLogin => "proxy_login",
            NotPassed::ContentCoding => "content_coding",
            NotPassed::TransferCoding => "transfer_coding",
        }
    }

    fn of_word(word: &str) -> Option<NotPassed> {
        NotPassed::ALL.into_iter().find(|n| n.word() == word)
    }

    fn text(self) -> &'static str {
        match self {
            NotPassed::Interim => "a status below 200 is no answer to this request",
            NotPassed::Redirect => "the relay follows no redirect; name the place itself as the upstream",
            NotPassed::ProxyLogin => "it is about a proxy this client does not see",
            NotPassed::ContentCoding => {
                "its body is in a content coding, which the relay asked not to get"
            }
            NotPassed::TransferCoding => {
                "its body is in a transfer coding other than chunked, which the relay asked not to get"
            }
        }
    }
}

/// Why an exchange has no upstream answer. The word is what the log holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    Connect(String),
    Tls(String),
    Proxy(String),
    Timeout,
    Protocol(String),
    TooLarge,
    /// The upstream answered, and the relay does not pass that on.
    NotPassed {
        status: u16,
        why: NotPassed,
    },
    /// Replay: the record holds no exchange for these forwarded bytes.
    ReplayMiss,
    /// The client closed its connection before the upstream answered; the
    /// upstream call was dropped then.
    ClientGone,
    /// The relay was told to stop before the upstream answered.
    Shutdown,
    /// Replay: the recorded exchange ended in this fault (its word).
    Replayed(&'static str),
}

/// Every fault word a record can hold, as [`Fault::word`] writes them.
pub const FAULT_WORDS: [&str; 10] = [
    "connect",
    "tls",
    "proxy",
    "timeout",
    "protocol",
    "too_large",
    "not_passed",
    "replay_miss",
    "client_gone",
    "shutdown",
];

/// The word as this build knows it, or `None` for one it does not.
fn known_fault(word: &str) -> Option<&'static str> {
    FAULT_WORDS.iter().copied().find(|w| *w == word)
}

/// The status the edge answers for a fault, by its word, so a replayed fault
/// is answered as the live one was. `client_gone` is answered neither live
/// nor replayed: nobody is there when it is recorded (a replay holds such an
/// exchange until its own client has left). Its status is what the edge
/// writes to a connection that is already closed.
fn fault_status(word: &str) -> StatusCode {
    match word {
        "timeout" | "client_gone" => StatusCode::GATEWAY_TIMEOUT,
        "shutdown" => StatusCode::SERVICE_UNAVAILABLE,
        "replay_miss" => StatusCode::NOT_FOUND,
        _ => StatusCode::BAD_GATEWAY,
    }
}

impl Fault {
    pub fn word(&self) -> &'static str {
        match self {
            Fault::Connect(_) => "connect",
            Fault::Tls(_) => "tls",
            Fault::Proxy(_) => "proxy",
            Fault::Timeout => "timeout",
            Fault::Protocol(_) => "protocol",
            Fault::TooLarge => "too_large",
            Fault::NotPassed { .. } => "not_passed",
            Fault::ReplayMiss => "replay_miss",
            Fault::ClientGone => "client_gone",
            Fault::Shutdown => "shutdown",
            Fault::Replayed(word) => word,
        }
    }

    pub fn message(&self) -> String {
        match self {
            Fault::Connect(m) => format!("could not connect to the upstream: {m}"),
            Fault::Tls(m) => format!("TLS with the upstream failed: {m}"),
            Fault::Proxy(m) => format!("the HTTPS proxy refused the tunnel: {m}"),
            Fault::Timeout => "the upstream did not answer within the relay's time limit".into(),
            Fault::Protocol(m) => format!("the upstream's answer could not be read: {m}"),
            Fault::TooLarge => {
                format!("the upstream's reply is larger than {MAX_REPLY_BYTES} bytes")
            }
            Fault::NotPassed { status, why } => format!(
                "the upstream answered {status}, which is not passed on: {}",
                why.text()
            ),
            Fault::ReplayMiss => {
                "replay: the record holds no exchange for this request; nothing was called".into()
            }
            Fault::ClientGone => {
                "the client left before the upstream answered; the upstream call was dropped".into()
            }
            Fault::Shutdown => {
                "the relay was stopped before the upstream answered; the upstream call was dropped"
                    .into()
            }
            Fault::Replayed(word) => {
                format!(
                    "replay: the recorded exchange ended in the fault {word}; nothing was called"
                )
            }
        }
    }

    /// The status the edge answers: a gateway timeout, 503 when the relay is
    /// stopping, 404 for a replay miss, otherwise a gateway fault.
    pub fn status(&self) -> StatusCode {
        fault_status(self.word())
    }
}

fn sha(bytes: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&Sha256::digest(bytes));
    out
}

fn chain_next(prev: &[u8; 32], line: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(CHAIN_TAG);
    h.update(prev);
    h.update(line.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&h.finalize());
    out
}

/// A header value as one log field: tabs and line ends become spaces.
fn field(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

/// The record a relay writes as it serves.
#[derive(Debug)]
pub struct Record {
    dir: PathBuf,
    head: [u8; 32],
    /// Exchanges recorded so far.
    count: u64,
    /// The bytes of `relay.log` as this record left it.
    end: u64,
    /// Set when no line may be written after those that are there.
    broken: Option<&'static str>,
    /// Set when no further exchange may be begun: the record is broken, or so
    /// near its bound that only the exchanges already begun have room.
    closed: RecordClosed,
}

/// The room a record keeps under [`MAX_RECORD_BYTES`] for the lines of the
/// exchanges already begun: with less, no further one is begun.
const LINE_ROOM: u64 = 1 << 20;

impl Record {
    /// Opens a new record in `dir` (created if absent; refused if it holds
    /// anything) and writes the header line.
    pub fn create(dir: &Path, cfg: &RelayConfig) -> Result<Record, String> {
        // Packet HARDEN-1: the record holds every request and answer whole;
        // no other account of the machine enters its directory. It is this
        // account's own, made closed or closed before anything is written,
        // and empty once closed.
        crate::private::keep_empty(dir)?;
        std::fs::create_dir(dir.join("exchanges"))
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let mode = match &cfg.mode {
            Mode::Live { url, .. } => format!("mode=live\tupstream={}", url.display()),
            Mode::Replay { from } => {
                let head = read_text(&from.join("relay.head"))?;
                format!("mode=replay\tof={}", field(head.trim()))
            }
        };
        let line = format!(
            "om-relay-v1\t{mode}\tmodel={}\tcontext_window={}",
            field(&cfg.model),
            cfg.context_window
        );
        let mut r = Record {
            dir: dir.to_path_buf(),
            head: [0u8; 32],
            count: 0,
            end: 0,
            broken: None,
            closed: RecordClosed::default(),
        };
        r.append(&line)?;
        Ok(r)
    }

    /// Writes no more, for `why`; returns the words of the refusal.
    fn close(&mut self, why: &'static str) -> String {
        self.broken = Some(why);
        let _ = self.closed.set(why);
        format!("{}: {why}", self.dir.join("relay.log").display())
    }

    fn append(&mut self, line: &str) -> Result<(), String> {
        let log = self.dir.join("relay.log");
        let failed = |e: std::io::Error| format!("{}: {e}", log.display());
        if let Some(why) = self.broken {
            return Err(format!("{}: {why}", log.display()));
        }
        let next = chain_next(&self.head, line);
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log)
            .map_err(failed)?;
        // A line put after other bytes than the ones left here could join the
        // line before it.
        if f.metadata().map_err(failed)?.len() != self.end {
            return Err(self.close("the log is not as this relay left it and takes no more"));
        }
        let full = format!("{line}\tchain={}\n", hex(&next));
        let end = self.end + full.len() as u64;
        if end > MAX_RECORD_BYTES {
            return Err(
                self.close("the log is at the most a record's file may be and takes no more")
            );
        }
        // The line counts once the head names it. The new head is on disk
        // before its name is, so a crash leaves the old head or the new one.
        let tmp = self.dir.join("relay.head.tmp");
        let head = self.dir.join("relay.head");
        let seal = || {
            let mut t = std::fs::File::create(&tmp)?;
            t.write_all(format!("{}\n", hex(&next)).as_bytes())?;
            t.sync_all()?;
            std::fs::rename(&tmp, &head)
        };
        append_whole(&mut f, self.end, full.as_bytes(), seal).map_err(|e| {
            if e.left_torn {
                self.close("the log is left with a part of a line and takes no more");
            }
            failed(e.why)
        })?;
        self.head = next;
        self.end = end;
        if end + LINE_ROOM > MAX_RECORD_BYTES {
            // The room left is for the lines of exchanges already begun.
            let _ = self
                .closed
                .set("the log is at the most a record's file may be and takes no more");
        }
        // The names of the head and, the first time, of the log.
        om_private::sync_parent(&head).map_err(|e| {
            self.close("the folder of the record could not be synced; it takes no more");
            failed(e)
        })
    }

    /// Writes one exchange and chains it. Returns its number, from 1.
    pub fn exchange(
        &mut self,
        request: &[u8],
        forwarded: &[u8],
        outcome: &Result<Answer, Fault>,
        timing: Option<Duration>,
    ) -> Result<u64, String> {
        let seq = self.count + 1;
        let ex = self.dir.join("exchanges");
        // Synced, with their names, before the line that names their bytes.
        let write = |name: String, bytes: &[u8]| {
            let p = ex.join(name);
            std::fs::File::create(&p)
                .and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()))
                .map_err(|e| format!("{}: {e}", p.display()))
        };
        write(format!("{seq:06}.request.json"), request)?;
        write(format!("{seq:06}.forwarded.json"), forwarded)?;
        let mut line = format!(
            "seq={seq}\trequest={}\tforwarded={}",
            hex(&sha(request)),
            hex(&sha(forwarded))
        );
        match outcome {
            Ok(a) => {
                write(format!("{seq:06}.response.body"), &a.body)?;
                let _ = write!(
                    line,
                    "\toutcome=status:{}\tcontent_type={}\tresponse={}\tresponse_bytes={}",
                    a.status,
                    field(&a.content_type),
                    hex(&sha(&a.body)),
                    a.body.len()
                );
                for (header, name) in PASSED_HEADERS {
                    if let Some((_, v)) = a.passed.iter().find(|(h, _)| *h == header) {
                        let _ = write!(line, "\t{name}={}", field(v));
                    }
                }
            }
            Err(f) => {
                let _ = write!(line, "\toutcome=fault:{}", f.word());
                if let Fault::NotPassed { status, why } = f {
                    let _ = write!(
                        line,
                        "\tupstream_status={status}\tnot_passed={}",
                        why.word()
                    );
                }
            }
        }
        om_private::sync_parent(&ex.join("any")).map_err(|e| format!("{}: {e}", ex.display()))?;
        self.append(&line)?;
        self.count = seq;
        // The exchange is recorded by now. Its duration is not in the chain,
        // and losing it does not unrecord it.
        if let Some(t) = timing {
            let p = self.dir.join("timings.log");
            let wrote = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&p)
                .and_then(|mut f| writeln!(f, "seq={seq}\tupstream_ms={}", t.as_millis()));
            if let Err(e) = wrote {
                eprintln!("om-server: warning: {}: {e}", p.display());
            }
        }
        Ok(seq)
    }

    pub fn head(&self) -> [u8; 32] {
        self.head
    }

    pub fn count(&self) -> u64 {
        self.count
    }
}

/// A text file of a record.
fn read_text(path: &Path) -> Result<String, String> {
    let said = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let bytes = read_regular(path, MAX_RECORD_BYTES).map_err(|e| said(&e))?;
    String::from_utf8(bytes).map_err(|e| said(&e))
}

/// One exchange as [`verify`] read it back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exchange {
    pub seq: u64,
    pub request: Vec<u8>,
    pub forwarded: Vec<u8>,
    /// The upstream's answer, or the fault's word.
    pub outcome: Result<Answer, String>,
    /// Of a `not_passed` fault: the upstream's status, and why it stayed here.
    pub not_passed: Option<(u16, NotPassed)>,
    /// From `timings.log`, when the record has one for this exchange.
    pub upstream_ms: Option<u64>,
}

/// A record read back and checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified {
    /// The header line's fields, in order.
    pub header: Vec<(String, String)>,
    pub exchanges: Vec<Exchange>,
    pub head: [u8; 32],
}

fn fields(line: &str) -> Vec<(String, String)> {
    line.split('\t')
        .filter_map(|f| f.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn get<'a>(f: &'a [(String, String)], key: &str) -> Option<&'a str> {
    f.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

/// Reads the record in `dir` and checks all of it: every line's chain digest,
/// every file's digest against its line, the exchange numbers in order, and
/// the head file against the last line. The first thing that does not hold
/// is the error, by line.
pub fn verify(dir: &Path) -> Result<Verified, String> {
    let log = read_text(&dir.join("relay.log"))?;
    if !log.is_empty() && !log.ends_with('\n') {
        return Err("relay.log: the last line has no end".into());
    }
    let mut timings: HashMap<u64, u64> = HashMap::new();
    // A record need not hold durations; a file of them that cannot be read is
    // still a fault of the record.
    let p = dir.join("timings.log");
    let t = match read_regular(&p, MAX_RECORD_BYTES) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        read => read.map_err(|e| format!("{}: {e}", p.display()))?,
    };
    {
        for l in String::from_utf8_lossy(&t).lines() {
            let f = fields(l);
            if let (Some(s), Some(ms)) = (
                get(&f, "seq").and_then(|v| v.parse().ok()),
                get(&f, "upstream_ms").and_then(|v| v.parse().ok()),
            ) {
                timings.insert(s, ms);
            }
        }
    }
    let mut head = [0u8; 32];
    let mut header = None;
    let mut exchanges = Vec::new();
    for (n, full) in log.lines().enumerate() {
        let at = n + 1;
        let (line, chain) = full
            .rsplit_once("\tchain=")
            .ok_or_else(|| format!("relay.log line {at}: no chain digest"))?;
        let next = chain_next(&head, line);
        if hex(&next) != chain {
            return Err(format!(
                "relay.log line {at}: the chain digest does not follow from the line before it"
            ));
        }
        head = next;
        if n == 0 {
            if !line.starts_with("om-relay-v1\t") {
                return Err("relay.log line 1: not an om-relay-v1 header".into());
            }
            header = Some(fields(line));
            continue;
        }
        let f = fields(line);
        let seq: u64 = get(&f, "seq")
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("relay.log line {at}: no exchange number"))?;
        if seq != exchanges.len() as u64 + 1 {
            return Err(format!(
                "relay.log line {at}: exchange {seq} where {} was due",
                exchanges.len() + 1
            ));
        }
        let read = |suffix: &str, key: &str| -> Result<Vec<u8>, String> {
            let p = dir.join("exchanges").join(format!("{seq:06}.{suffix}"));
            let bytes =
                read_regular(&p, MAX_RECORD_BYTES).map_err(|e| format!("{}: {e}", p.display()))?;
            let want =
                get(&f, key).ok_or_else(|| format!("relay.log line {at}: no {key} digest"))?;
            if hex(&sha(&bytes)) != want {
                return Err(format!(
                    "{}: its bytes are not the ones relay.log line {at} recorded",
                    p.display()
                ));
            }
            Ok(bytes)
        };
        let request = read("request.json", "request")?;
        let forwarded = read("forwarded.json", "forwarded")?;
        let outcome =
            get(&f, "outcome").ok_or_else(|| format!("relay.log line {at}: no outcome"))?;
        let outcome = if let Some(status) = outcome.strip_prefix("status:") {
            let body = read("response.body", "response")?;
            Ok(Answer {
                status: status
                    .parse()
                    .map_err(|_| format!("relay.log line {at}: status {status}"))?,
                content_type: get(&f, "content_type").unwrap_or("").to_string(),
                passed: PASSED_HEADERS
                    .iter()
                    .filter_map(|(header, name)| Some((*header, get(&f, name)?.to_string())))
                    .collect(),
                body,
            })
        } else if let Some(word) = outcome.strip_prefix("fault:") {
            Err(word.to_string())
        } else {
            return Err(format!("relay.log line {at}: outcome {outcome}"));
        };
        let not_passed = if outcome == Err("not_passed".to_string()) {
            let said = (
                get(&f, "upstream_status").and_then(|v| v.parse().ok()),
                get(&f, "not_passed").and_then(NotPassed::of_word),
            );
            let (Some(status), Some(why)) = said else {
                return Err(format!(
                    "relay.log line {at}: a not_passed fault without the upstream's status and \
                     a reason this build knows"
                ));
            };
            Some((status, why))
        } else {
            None
        };
        exchanges.push(Exchange {
            seq,
            request,
            forwarded,
            outcome,
            not_passed,
            upstream_ms: timings.get(&seq).copied(),
        });
    }
    let header = header.ok_or("relay.log: empty")?;
    let stated = read_text(&dir.join("relay.head"))?;
    if stated.trim() != hex(&head) {
        return Err("relay.head is not the chain digest of relay.log's last line".into());
    }
    Ok(Verified {
        header,
        exchanges,
        head,
    })
}

/// A relay as the edge holds it.
#[derive(Debug)]
pub struct Relay {
    cfg: RelayConfig,
    record: Arc<Mutex<Record>>,
    /// Replay: forwarded-bytes digest to every outcome recorded for those
    /// bytes, in the record's order, and how many of them have been given.
    recorded: Mutex<HashMap<[u8; 32], Replayable>>,
    /// The record's own note that it takes no more, read without its lock.
    closed: RecordClosed,
    /// Set once by [`Relay::stop`]; every waiting exchange ends on it.
    stopping: tokio::sync::watch::Sender<bool>,
    /// Exchanges begun and not yet recorded.
    in_flight: tokio::sync::watch::Sender<usize>,
}

/// The outcomes a record holds for one request's bytes.
#[derive(Debug, Default)]
struct Replayable {
    outcomes: Vec<Result<Answer, Fault>>,
    given: usize,
}

/// Counts one exchange in flight until it is dropped.
struct InFlight<'a>(&'a tokio::sync::watch::Sender<usize>);

impl<'a> InFlight<'a> {
    fn begin(count: &'a tokio::sync::watch::Sender<usize>) -> InFlight<'a> {
        count.send_modify(|n| *n += 1);
        InFlight(count)
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.send_modify(|n| *n -= 1);
    }
}

/// Two relays are the same only when they are the same relay: each owns its
/// record. (The edge's configuration compares by value.)
impl PartialEq for Relay {
    fn eq(&self, other: &Relay) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for Relay {}

/// What the edge answers for one request.
#[derive(Debug)]
pub struct Relayed {
    /// The exchange's number in the record (the `x-om-request-id` header).
    pub seq: u64,
    pub outcome: Result<Answer, Fault>,
}

/// A body the relay does not forward, in the edge's words (HTTP 400).
#[derive(Debug, PartialEq, Eq)]
pub struct Unforwardable(pub String);

/// Whether `host` is written as an IPv4 loopback address (127.0.0.0/8).
///
/// Only the literal counts. A name is resolved when the connection is made,
/// and a hosts file or a resolver can point any name, `localhost` included,
/// at another machine (review N-135-1); checking the resolved addresses here
/// would not bind the later connection to them. A literal address is
/// connected to as written, with no lookup.
fn literal_loopback(host: &str) -> bool {
    host.parse::<std::net::Ipv4Addr>()
        .is_ok_and(|a| a.is_loopback())
}

impl Relay {
    /// Opens the record (and, for a replay, verifies and loads the record it
    /// answers from) before anything listens.
    pub fn open(cfg: RelayConfig) -> Result<Relay, String> {
        if cfg.model.is_empty() {
            return Err("the upstream model id is empty".into());
        }
        if cfg.context_window == 0 {
            return Err("--context-window 0: need the positions the upstream takes".into());
        }
        let mut recorded: HashMap<[u8; 32], Replayable> = HashMap::new();
        match &cfg.mode {
            Mode::Live { url, bearer, .. } => {
                if let Some(key) = bearer {
                    bearer_value(key.expose()).map_err(|e| format!("the upstream key: {e}"))?;
                }
                // A token is never sent in the clear to another machine.
                if bearer.is_some() && !url.tls && !literal_loopback(&url.host) {
                    return Err(format!(
                        "{}: a bearer token is not sent over plain http to a host that is not \
                         this machine; use an https URL, or write this machine as 127.0.0.1 \
                         (a name, localhost included, is resolved and is not trusted)",
                        url.display()
                    ));
                }
                if url.tls && !cfg!(feature = "upstream-tls") {
                    return Err(format!(
                        "{}: an https upstream needs a build with the cargo feature upstream-tls \
                         (cargo build -p om-server --features upstream-tls)",
                        url.display()
                    ));
                }
            }
            Mode::Replay { from } => {
                let v = verify(from).map_err(|e| format!("--replay {}: {e}", from.display()))?;
                let model = get(&v.header, "model").unwrap_or("");
                if model != cfg.model {
                    return Err(format!(
                        "--replay {}: recorded for model {model}, asked to serve {}",
                        from.display(),
                        cfg.model
                    ));
                }
                for e in v.exchanges {
                    let outcome = match (e.outcome, e.not_passed) {
                        // An earlier build recorded such a status as an
                        // answer. It is none, so it is the fault it would be
                        // now, for the client and in this relay's own record.
                        (Ok(a), _) if a.status < 200 => Err(Fault::NotPassed {
                            status: a.status,
                            why: NotPassed::Interim,
                        }),
                        (Ok(a), _) => Ok(a),
                        // Answered in the live answer's own words.
                        (Err(_), Some((status, why))) => Err(Fault::NotPassed { status, why }),
                        (Err(word), None) => {
                            Err(Fault::Replayed(known_fault(&word).ok_or_else(|| {
                                format!(
                                "--replay {}: exchange {} ended in the fault {word}, which this \
                                 build does not know and so cannot answer",
                                from.display(),
                                e.seq
                            )
                            })?))
                        }
                    };
                    recorded
                        .entry(sha(&e.forwarded))
                        .or_default()
                        .outcomes
                        .push(outcome);
                }
            }
        }
        let record = Record::create(&cfg.run_dir, &cfg)?;
        Ok(Relay {
            cfg,
            closed: Arc::clone(&record.closed),
            record: Arc::new(Mutex::new(record)),
            recorded: Mutex::new(recorded),
            stopping: tokio::sync::watch::Sender::new(false),
            in_flight: tokio::sync::watch::Sender::new(0),
        })
    }

    /// `None` while the record takes exchanges; why it does not once it
    /// stopped. No further exchange is then begun.
    pub fn closed(&self) -> Option<&'static str> {
        self.closed.get().copied()
    }

    /// Tells every exchange still waiting on the upstream to end now, as the
    /// fault `shutdown`, and every later one to end so at once. Not undone.
    pub fn stop(&self) {
        self.stopping.send_replace(true);
    }

    /// Resolves when no exchange is in flight: each one begun has been
    /// recorded or has failed to be. After [`Relay::stop`] that is soon.
    pub async fn settled(&self) {
        let mut n = self.in_flight.subscribe();
        // The sender is this relay's own field, so the wait cannot end on a
        // closed channel while `self` is borrowed.
        let _ = n.wait_for(|n| *n == 0).await;
    }

    /// Replay: the next outcome recorded for these forwarded bytes.
    fn replayed(&self, forwarded: &[u8]) -> Result<Answer, Fault> {
        let mut all = self.recorded.lock().unwrap_or_else(|p| p.into_inner());
        let Some(r) = all.get_mut(&sha(forwarded)) else {
            return Err(Fault::ReplayMiss);
        };
        // Past the end the last recorded outcome stands.
        let at = r.given.min(r.outcomes.len() - 1);
        r.given += 1;
        r.outcomes[at].clone()
    }

    pub fn config(&self) -> &RelayConfig {
        &self.cfg
    }

    /// The chain head and the number of exchanges recorded so far.
    pub fn state(&self) -> ([u8; 32], u64) {
        let r = self.record.lock().unwrap_or_else(|p| p.into_inner());
        (r.head(), r.count())
    }

    /// The bytes to send upstream for a client's body: the same JSON object
    /// with `model` set to the upstream's id. A body that is not an object,
    /// names another model, or asks for a stream is not forwarded.
    pub fn forwardable(&self, body: &[u8]) -> Result<Vec<u8>, Unforwardable> {
        let mut v: serde_json::Value = serde_json::from_slice(body)
            .map_err(|e| Unforwardable(format!("the body is not JSON: {e}")))?;
        let Some(obj) = v.as_object_mut() else {
            return Err(Unforwardable("the body is not a JSON object".into()));
        };
        match obj.get("model") {
            None | Some(serde_json::Value::Null) => {}
            Some(serde_json::Value::String(m)) if *m == self.cfg.model => {}
            Some(other) => {
                return Err(Unforwardable(format!(
                    "model {other}: this server relays {} only",
                    self.cfg.model
                )))
            }
        }
        match obj.get("stream") {
            None | Some(serde_json::Value::Null | serde_json::Value::Bool(false)) => {}
            // An upstream may read 1 or "true" as true, so the relay does not
            // pass on what it would have to guess at.
            Some(other) => {
                return Err(Unforwardable(format!(
                    "stream {other}: the relay answers whole replies only; streamed replies are \
                     not built"
                )))
            }
        }
        // Packet SC-3: the lane is this server's scheduling member, read by
        // the engine routes' rules and not forwarded. The relay schedules
        // nothing, and an upstream that refuses unknown members would refuse
        // the call; dropping it also keeps the forwarded bytes, which a
        // replay is keyed by, those of a body without one.
        if let Some(lane) = obj.remove("lane") {
            let wire: Option<crate::text::WireLane> = serde_json::from_value(lane)
                .map_err(|e| Unforwardable(format!("lane: not a valid lane object: {e}")))?;
            crate::text::lane_of(wire).map_err(|e| Unforwardable(e.to_string()))?;
        }
        obj.insert("model".into(), self.cfg.model.clone().into());
        Ok(v.to_string().into_bytes())
    }

    /// One exchange: call the upstream (or the record), write the exchange,
    /// then answer. A record that cannot be written is the error: the client
    /// is then told the server failed, and is not given an unrecorded answer.
    ///
    /// `client_gone` resolves when the client stops waiting. A live exchange
    /// ends on the first of: the upstream's answer, the time limit, the
    /// client leaving, [`Relay::stop`]. On the last two the upstream call is
    /// dropped (its connection closes) and the exchange is recorded as that
    /// fault, so it is in the record however the wait ended. A replayed
    /// exchange is answered at once from the record, except a recorded
    /// `client_gone`, which is held until the client leaves or the relay
    /// stops.
    pub async fn exchange(
        &self,
        request: Bytes,
        forwarded: Vec<u8>,
        client_gone: impl std::future::Future<Output = ()>,
    ) -> Result<Relayed, String> {
        // An upstream call may cost money: none is made whose exchange could
        // not be recorded.
        if let Some(why) = self.closed() {
            return Err(format!("the record takes no more: {why}"));
        }
        let _counted = InFlight::begin(&self.in_flight);
        let started = Instant::now();
        let (outcome, timing) = match &self.cfg.mode {
            Mode::Replay { .. } => {
                let got = match self.replayed(&forwarded) {
                    // The live client was given nothing: it had left. An
                    // answer here would be one the recorded run never had
                    // (a harness retries on it), so the exchange is held
                    // until this client leaves too, or the relay stops.
                    Err(Fault::Replayed(word)) if word == Fault::ClientGone.word() => {
                        let mut stopping = self.stopping.subscribe();
                        tokio::select! {
                            () = client_gone => Err(Fault::Replayed(word)),
                            _ = stopping.wait_for(|s| *s) => Err(Fault::Shutdown),
                        }
                    }
                    other => other,
                };
                (got, None)
            }
            Mode::Live {
                url,
                bearer,
                timeout,
            } => {
                let mut stopping = self.stopping.subscribe();
                let got = tokio::select! {
                    // An answer that has arrived is taken before any reason
                    // to stop waiting for it.
                    biased;
                    got = tokio::time::timeout(
                        *timeout,
                        call(
                            url,
                            bearer.as_ref().map(UpstreamKey::expose),
                            forwarded.clone(),
                        ),
                    ) => got.unwrap_or(Err(Fault::Timeout)),
                    () = client_gone => Err(Fault::ClientGone),
                    _ = stopping.wait_for(|s| *s) => Err(Fault::Shutdown),
                };
                (got, Some(started.elapsed()))
            }
        };
        let record = self.record.clone();
        let (outcome, seq) = tokio::task::spawn_blocking(move || {
            let mut r = record.lock().unwrap_or_else(|p| p.into_inner());
            let seq = r.exchange(&request, &forwarded, &outcome, timing)?;
            Ok::<_, String>((outcome, seq))
        })
        .await
        .map_err(|e| format!("the record writer ended abnormally: {e}"))??;
        Ok(Relayed { seq, outcome })
    }
}

/// What `GET /v1/engine` says of a relay.
pub fn info_json(relay: &Relay) -> serde_json::Value {
    let (head, count) = relay.state();
    let c = relay.config();
    let mode = match &c.mode {
        Mode::Live { url, timeout, .. } => serde_json::json!({
            "mode": "live", "upstream": url.display(), "timeout_seconds": timeout.as_secs(),
            "max_reply_bytes": MAX_REPLY_BYTES}),
        Mode::Replay { from } => serde_json::json!({
            "mode": "replay", "from": from.display().to_string()}),
    };
    serde_json::json!({
        "relay": mode,
        "model": c.model,
        "context_window": c.context_window,
        "run_dir": c.run_dir.display().to_string(),
        "exchanges": count,
        "head": hex(&head),
    })
}

/// A spawned task that is aborted when this is dropped.
struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

trait Io: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Io for T {}

/// The proxy an https upstream is reached through, from `HTTPS_PROXY` (or
/// `https_proxy`), unless `NO_PROXY` names the host (exactly, as a suffix
/// after a dot, or `*`). Only `http://HOST:PORT` proxies are taken.
fn proxy_for(host: &str) -> Result<Option<(String, u16)>, Fault> {
    let var = |a: &str, b: &str| std::env::var(a).or_else(|_| std::env::var(b)).ok();
    let Some(proxy) = var("HTTPS_PROXY", "https_proxy").filter(|p| !p.is_empty()) else {
        return Ok(None);
    };
    if let Some(no) = var("NO_PROXY", "no_proxy") {
        for entry in no.split(',').map(str::trim).filter(|e| !e.is_empty()) {
            let e = entry.trim_start_matches("*.").trim_start_matches('.');
            if entry == "*" || host == e || host.ends_with(&format!(".{e}")) {
                return Ok(None);
            }
        }
    }
    let rest = proxy
        .strip_prefix("http://")
        .ok_or_else(|| Fault::Proxy("HTTPS_PROXY is not an http:// address".into()))?;
    let rest = rest.trim_end_matches('/');
    if rest.contains('@') {
        return Err(Fault::Proxy(
            "HTTPS_PROXY carries user info, which is not taken".into(),
        ));
    }
    let (h, p) = rest
        .rsplit_once(':')
        .ok_or_else(|| Fault::Proxy("HTTPS_PROXY names no port".into()))?;
    let p = p
        .parse()
        .map_err(|_| Fault::Proxy("HTTPS_PROXY's port is not a number".into()))?;
    Ok(Some((h.to_string(), p)))
}

/// Opens a tunnel to `host:port` through an HTTP proxy (`CONNECT`).
async fn tunnel(proxy: &(String, u16), host: &str, port: u16) -> Result<TcpStream, Fault> {
    let mut s = TcpStream::connect((proxy.0.as_str(), proxy.1))
        .await
        .map_err(|e| Fault::Proxy(format!("{}:{}: {e}", proxy.0, proxy.1)))?;
    let ask = format!("CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n");
    s.write_all(ask.as_bytes())
        .await
        .map_err(|e| Fault::Proxy(e.to_string()))?;
    // Read the answer's head byte by byte: nothing past it may be consumed.
    let mut head = Vec::new();
    let mut b = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        if head.len() > 16 * 1024 {
            return Err(Fault::Proxy("the proxy's answer has no end".into()));
        }
        let n = s
            .read(&mut b)
            .await
            .map_err(|e| Fault::Proxy(e.to_string()))?;
        if n == 0 {
            return Err(Fault::Proxy("the proxy closed the connection".into()));
        }
        head.push(b[0]);
    }
    let first = String::from_utf8_lossy(&head);
    let first = first.lines().next().unwrap_or("");
    let ok = first
        .split(' ')
        .nth(1)
        .is_some_and(|code| code.starts_with('2'));
    if !ok {
        return Err(Fault::Proxy(format!("{host}:{port}: {first}")));
    }
    Ok(s)
}

/// What the relay offers an https upstream: every version the library has and
/// the groups of [`crate::tls::upstream_groups`], the hybrid one first.
#[cfg(feature = "upstream-tls")]
async fn tls(stream: TcpStream, host: &str) -> Result<Box<dyn Io>, Fault> {
    use tokio_rustls::rustls::{pki_types::ServerName, ClientConfig, RootCertStore};
    let mut roots = RootCertStore::empty();
    let found = rustls_native_certs::load_native_certs();
    for cert in found.certs {
        // A root this build cannot read is skipped; none read is the fault.
        let _ = roots.add(cert);
    }
    if roots.is_empty() {
        return Err(Fault::Tls(format!(
            "no trust roots could be read from the platform ({} error(s))",
            found.errors.len()
        )));
    }
    let provider = Arc::new(tokio_rustls::rustls::crypto::CryptoProvider {
        kx_groups: crate::tls::upstream_groups(),
        ..tokio_rustls::rustls::crypto::aws_lc_rs::default_provider()
    });
    let config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| Fault::Tls(e.to_string()))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    let name = ServerName::try_from(host.to_string()).map_err(|e| Fault::Tls(e.to_string()))?;
    let s = tokio_rustls::TlsConnector::from(Arc::new(config))
        .connect(name, stream)
        .await
        .map_err(|e| Fault::Tls(e.to_string()))?;
    Ok(Box::new(s))
}

#[cfg(not(feature = "upstream-tls"))]
async fn tls(_stream: TcpStream, _host: &str) -> Result<Box<dyn Io>, Fault> {
    Err(Fault::Tls(
        "this build has no TLS (cargo feature upstream-tls)".into(),
    ))
}

async fn connect(url: &UpstreamUrl) -> Result<Box<dyn Io>, Fault> {
    if !url.tls {
        let s = TcpStream::connect((url.host.as_str(), url.port))
            .await
            .map_err(|e| Fault::Connect(format!("{}:{}: {e}", url.host, url.port)))?;
        let _ = s.set_nodelay(true);
        return Ok(Box::new(s));
    }
    let s = match proxy_for(&url.host)? {
        Some(proxy) => tunnel(&proxy, &url.host, url.port).await?,
        None => TcpStream::connect((url.host.as_str(), url.port))
            .await
            .map_err(|e| Fault::Connect(format!("{}:{}: {e}", url.host, url.port)))?,
    };
    let _ = s.set_nodelay(true);
    tls(s, &url.host).await
}

/// One `POST <prefix>/chat/completions` on a new connection.
async fn call(url: &UpstreamUrl, bearer: Option<&str>, body: Vec<u8>) -> Result<Answer, Fault> {
    request(url, "POST", CHAT_PATH, bearer, body).await
}

/// The `Authorization` value of an upstream key. The refusal names no byte of
/// the key.
fn bearer_value(key: &str) -> Result<HeaderValue, String> {
    let mut v = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|_| {
        "it holds a byte a header cannot carry (a line end, say); its value is not shown"
            .to_string()
    })?;
    v.set_sensitive(true);
    Ok(v)
}

/// Why an answer with this status and these headers is not passed on, if so.
/// The module's text says why for each. A coding is looked for on every line
/// and in every member of the list, and only where there is a body to be in it.
fn not_passed(status: StatusCode, headers: &HeaderMap, empty: bool) -> Option<NotPassed> {
    if status.is_informational() {
        return Some(NotPassed::Interim);
    }
    if status.is_redirection() {
        return Some(NotPassed::Redirect);
    }
    if status == StatusCode::PROXY_AUTHENTICATION_REQUIRED {
        return Some(NotPassed::ProxyLogin);
    }
    if empty {
        return None;
    }
    let codings = |name: hyper::header::HeaderName| -> Vec<Vec<u8>> {
        headers
            .get_all(name)
            .iter()
            .flat_map(|v| v.as_bytes().split(|b| *b == b','))
            .map(|c| c.trim_ascii().to_ascii_lowercase())
            .filter(|c| !c.is_empty())
            .collect()
    };
    if codings(CONTENT_ENCODING).iter().any(|c| c != b"identity") {
        return Some(NotPassed::ContentCoding);
    }
    let transfer = codings(TRANSFER_ENCODING);
    (!transfer.is_empty() && transfer != [b"chunked".to_vec()]).then_some(NotPassed::TransferCoding)
}

/// One request on a new connection; public so the transport can be checked
/// against a host other than a model's (the `#[ignore]`d network test).
pub async fn request(
    url: &UpstreamUrl,
    method: &str,
    path: &str,
    bearer: Option<&str>,
    body: Vec<u8>,
) -> Result<Answer, Fault> {
    let io = connect(url).await?;
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(io))
        .await
        .map_err(|e| Fault::Protocol(e.to_string()))?;
    // The connection's driver ends with this call, however the call ends: an
    // exchange dropped while it waits (time limit, client gone, stop) closes
    // the upstream connection then, not when the upstream next writes.
    let driver = AbortOnDrop(tokio::spawn(conn));
    let mut req = Request::builder()
        .method(method)
        .uri(format!("{}{path}", url.prefix))
        .header(HOST, url.host_header())
        .header(ACCEPT, "application/json")
        .header(ACCEPT_ENCODING, "identity")
        .header(CONNECTION, "close")
        .header("user-agent", "om-server-relay");
    if !body.is_empty() {
        req = req.header(CONTENT_TYPE, "application/json");
    }
    if let Some(token) = bearer {
        let v = bearer_value(token)
            .map_err(|e| Fault::Protocol(format!("nothing was sent; the bearer token: {e}")))?;
        req = req.header(AUTHORIZATION, v);
    }
    let req = req
        .body(Full::new(Bytes::from(body)))
        .map_err(|e| Fault::Protocol(e.to_string()))?;
    let resp = sender
        .send_request(req)
        .await
        .map_err(|e| Fault::Protocol(e.to_string()))?;
    let status = resp.status();
    let empty = hyper::body::Body::is_end_stream(resp.body());
    if let Some(why) = not_passed(status, resp.headers(), empty) {
        return Err(Fault::NotPassed {
            status: status.as_u16(),
            why,
        });
    }
    // As the record will hold it, so that a replay's answer is the same. A
    // list may come on several lines, and is one list on one line.
    let text = |name: &str| {
        let lines = resp.headers().get_all(name).iter();
        let lines: Option<Vec<&str>> = lines.map(|v| v.to_str().ok()).collect();
        let lines = lines.filter(|l| !l.is_empty())?;
        Some(field(&if name == ALLOW.as_str() {
            lines.join(", ")
        } else {
            lines[0].to_string()
        }))
    };
    let content_type = text(CONTENT_TYPE.as_str()).unwrap_or_default();
    let passed = PASSED_HEADERS
        .iter()
        .filter_map(|(header, _)| Some((*header, text(header)?)))
        .filter(|(_, v)| v.len() <= MAX_PASSED_HEADER_BYTES)
        .collect();
    let body = match Limited::new(resp.into_body(), MAX_REPLY_BYTES)
        .collect()
        .await
    {
        Ok(b) => b.to_bytes().to_vec(),
        Err(e)
            if e.downcast_ref::<http_body_util::LengthLimitError>()
                .is_some() =>
        {
            return Err(Fault::TooLarge);
        }
        Err(e) => return Err(Fault::Protocol(e.to_string())),
    };
    drop(driver);
    Ok(Answer {
        status: status.as_u16(),
        content_type,
        passed,
        body,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every fault a relay can record has a word of the list a replay reads
    /// by, and each word is answered with the status of its kind: a replayed
    /// fault is so answered as the live one was.
    #[test]
    fn every_fault_has_a_listed_word_and_the_status_of_its_kind() {
        let live = [
            Fault::Connect(String::new()),
            Fault::Tls(String::new()),
            Fault::Proxy(String::new()),
            Fault::Timeout,
            Fault::Protocol(String::new()),
            Fault::TooLarge,
            Fault::NotPassed {
                status: 307,
                why: NotPassed::Redirect,
            },
            Fault::ReplayMiss,
            Fault::ClientGone,
            Fault::Shutdown,
        ];
        let words: Vec<&str> = live.iter().map(Fault::word).collect();
        assert_eq!(words, FAULT_WORDS);
        for f in &live {
            let replayed = Fault::Replayed(known_fault(f.word()).unwrap());
            assert_eq!(replayed.word(), f.word());
            assert_eq!(replayed.status(), f.status(), "{}", f.word());
            assert!(replayed.message().contains(f.word()));
        }
        let status = |w: &str| fault_status(w).as_u16();
        assert_eq!(
            FAULT_WORDS.map(status),
            [502, 502, 502, 504, 502, 502, 502, 404, 504, 503]
        );
        assert_eq!(known_fault("novel"), None);
    }

    /// A record that verifies but holds a fault word this build does not
    /// know is not replayed: the replay could not say how the live edge
    /// answered it. Refused before the replay's own record is opened.
    #[test]
    fn a_record_with_a_fault_this_build_does_not_know_is_not_replayed() {
        let base = std::env::temp_dir().join(format!("om-relay-novel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (src, dst) = (base.join("src"), base.join("dst"));
        let cfg = |mode: Mode, run_dir: &Path| RelayConfig {
            mode,
            model: "m".into(),
            context_window: 8,
            run_dir: run_dir.to_path_buf(),
        };
        let live = Mode::Live {
            url: UpstreamUrl::parse("http://127.0.0.1:9/v1").unwrap(),
            bearer: None,
            timeout: Duration::from_secs(1),
        };
        let mut r = Record::create(&src, &cfg(live, &src)).unwrap();
        for name in ["000001.request.json", "000001.forwarded.json"] {
            std::fs::write(src.join("exchanges").join(name), b"{}").unwrap();
        }
        let digest = hex(&sha(b"{}"));
        r.append(&format!(
            "seq=1\trequest={digest}\tforwarded={digest}\toutcome=fault:novel"
        ))
        .unwrap();
        assert_eq!(
            verify(&src).unwrap().exchanges[0].outcome,
            Err("novel".to_string())
        );
        let err = Relay::open(cfg(Mode::Replay { from: src.clone() }, &dst)).unwrap_err();
        assert!(
            err.contains("exchange 1 ended in the fault novel, which this build does not know"),
            "{err}"
        );
        assert!(!dst.exists());
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// A `not_passed` fault is read with the upstream's status and a reason
    /// this build knows, or the record is refused by its line.
    #[test]
    fn a_not_passed_fault_is_read_only_with_its_status_and_reason() {
        let base = std::env::temp_dir().join(format!("om-relay-passed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        for (n, (said, read)) in [
            (
                "\tupstream_status=307\tnot_passed=redirect",
                Some((307, NotPassed::Redirect)),
            ),
            ("", None),
            ("\tnot_passed=redirect", None),
            ("\tupstream_status=307", None),
            ("\tupstream_status=3o7\tnot_passed=redirect", None),
            ("\tupstream_status=307\tnot_passed=novel", None),
        ]
        .into_iter()
        .enumerate()
        {
            let dir = base.join(n.to_string());
            let cfg = RelayConfig {
                mode: Mode::Live {
                    url: UpstreamUrl::parse("http://127.0.0.1:9/v1").unwrap(),
                    bearer: None,
                    timeout: Duration::from_secs(1),
                },
                model: "m".into(),
                context_window: 8,
                run_dir: dir.clone(),
            };
            let mut r = Record::create(&dir, &cfg).unwrap();
            for name in ["000001.request.json", "000001.forwarded.json"] {
                std::fs::write(dir.join("exchanges").join(name), b"{}").unwrap();
            }
            let digest = hex(&sha(b"{}"));
            r.append(&format!(
                "seq=1\trequest={digest}\tforwarded={digest}\toutcome=fault:not_passed{said}"
            ))
            .unwrap();
            match (verify(&dir), read) {
                (Ok(v), Some(_)) => assert_eq!(v.exchanges[0].not_passed, read),
                (Err(e), None) => assert!(
                    e.starts_with("relay.log line 2: a not_passed fault without the upstream's"),
                    "{e}"
                ),
                (got, want) => panic!(
                    "{said:?}: {:?} for {want:?}",
                    got.map(|v| v.exchanges.len())
                ),
            }
        }
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// Packet SC-3: a body's `lane` is checked by the engine routes' rules and
    /// not forwarded, so the upstream never sees this server's member and the
    /// forwarded bytes are those of the same body without it.
    #[test]
    fn a_lane_is_checked_and_not_forwarded() {
        let dir = std::env::temp_dir().join(format!("om-relay-lane-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let relay = Relay::open(RelayConfig {
            mode: Mode::Live {
                url: UpstreamUrl::parse("http://127.0.0.1:9/v1").unwrap(),
                bearer: None,
                timeout: Duration::from_secs(1),
            },
            model: "m".into(),
            context_window: 8,
            run_dir: dir.clone(),
        })
        .unwrap();
        let plain = br#"{"messages":[],"max_tokens":3}"#;
        let want = relay.forwardable(plain).unwrap();
        assert!(!String::from_utf8_lossy(&want).contains("lane"));
        let laned = br#"{"messages":[],"max_tokens":3,"lane":{"class":1,"agent":2,"workflow":3}}"#;
        assert_eq!(relay.forwardable(laned).unwrap(), want);
        assert_eq!(
            relay
                .forwardable(br#"{"messages":[],"max_tokens":3,"lane":null}"#)
                .unwrap(),
            want
        );
        for (body, why) in [
            (&br#"{"max_tokens":3,"lane":{"class":8}}"#[..], "class=8"),
            (br#"{"max_tokens":3,"lane":{"agent":0}}"#, "agent 0"),
            (
                br#"{"max_tokens":3,"lane":{"rank":1}}"#,
                "not a valid lane object",
            ),
        ] {
            let Unforwardable(e) = relay.forwardable(body).unwrap_err();
            assert!(e.contains(why), "{e}");
        }
        drop(relay);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Packet HARDEN-1: the record's directory, made by the relay or found
    /// empty and open, is closed to every other account before a line is
    /// written into it.
    #[cfg(unix)]
    #[test]
    fn private_the_relay_record_is_closed_to_other_accounts() {
        use std::os::unix::fs::PermissionsExt;
        let base = std::env::temp_dir().join(format!("om-relay-private-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (made, found) = (base.join("made"), base.join("found"));
        std::fs::create_dir_all(&found).unwrap();
        // The base folder is closed whatever the umask is (third review,
        // finding R3-5): under umask 000 it is made writable by every
        // account, and the rule on the directories above a record refuses
        // that, which is not what this test is about.
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::set_permissions(&found, std::fs::Permissions::from_mode(0o755)).unwrap();
        for dir in [&made, &found] {
            let cfg = RelayConfig {
                mode: Mode::Live {
                    url: UpstreamUrl::parse("http://127.0.0.1:9/v1").unwrap(),
                    bearer: None,
                    timeout: Duration::from_secs(1),
                },
                model: "m".into(),
                context_window: 8,
                run_dir: dir.to_path_buf(),
            };
            Record::create(dir, &cfg).unwrap();
            let mode = std::fs::metadata(dir).unwrap().permissions().mode() & 0o7777;
            assert_eq!(mode, 0o700, "{}", dir.display());
        }
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// Packet HARDEN-1: nothing that holds the upstream's key prints it.
    #[test]
    fn the_upstream_key_is_in_no_debug_text() {
        let key = UpstreamKey::new("sk-relay-test-key-0123456789".to_string());
        let mode = Mode::Live {
            url: UpstreamUrl::parse("https://api.example.com/v1").unwrap(),
            bearer: Some(key.clone()),
            timeout: Duration::from_secs(1),
        };
        for printed in [
            format!("{key:?}"),
            format!("{mode:?}"),
            format!("{mode:#?}"),
        ] {
            assert!(!printed.contains("sk-relay"), "{printed}");
            assert!(printed.contains("UpstreamKey(withheld)"), "{printed}");
        }
        assert_eq!(key.expose(), "sk-relay-test-key-0123456789");
    }

    /// Review N-135-1: only an address written as IPv4 loopback is this
    /// machine for the purpose of sending a token in the clear. A name is
    /// not, whatever it usually resolves to, and neither is a short or
    /// zero-padded form that some resolvers read as 127.0.0.1.
    #[test]
    fn only_a_written_loopback_address_is_this_machine() {
        for yes in ["127.0.0.1", "127.8.9.1", "127.255.255.254"] {
            assert!(literal_loopback(yes), "{yes}");
        }
        for no in [
            "localhost",
            "localhost.localdomain",
            "ip6-localhost",
            "127.1",
            "0127.0.0.1",
            "0.0.0.0",
            "128.0.0.1",
            "10.0.0.1",
            "127.0.0.1.example.com",
            "",
        ] {
            assert!(!literal_loopback(no), "{no}");
        }
    }

    /// A line that would pass the most a record's file may be is refused, and
    /// the record takes no more: the log would no longer be read.
    #[test]
    fn a_log_at_the_most_a_file_may_be_takes_no_more_lines() {
        for (at, taken) in [
            (MAX_RECORD_BYTES - 10, false),
            (MAX_RECORD_BYTES - LINE_ROOM, true),
        ] {
            let dir = std::env::temp_dir().join(format!(
                "om-server-relay-full-{}-{taken}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let log = std::fs::File::create(dir.join("relay.log")).unwrap();
            log.set_len(at).unwrap();
            let mut r = Record {
                dir: dir.clone(),
                head: [0; 32],
                count: 0,
                end: at,
                broken: None,
                closed: RecordClosed::default(),
            };
            let said = r.append("seq=1");
            assert_eq!(said.is_ok(), taken, "{said:?}");
            // Either way no further exchange is begun; one already begun
            // still has its line where there is room for it.
            assert!(r.closed.get().is_some());
            assert_eq!(r.append("seq=2").is_ok(), taken);
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}
