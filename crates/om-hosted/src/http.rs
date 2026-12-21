//! A small blocking HTTP/1.1 client for the hosted edge: one request per
//! connection, over TLS for every host that is not loopback.
//!
//! Provenance: written in this repository (2026-12-20). No HTTP client crate
//! is in the workspace's lock file; `om-harness-model::http` is the model
//! edge's own plain client, which this crate cannot depend on (that crate
//! depends on this one), so the reader is written again here. Owed: one
//! reader for both edges. TLS is rustls 0.23 with the aws-lc-rs provider and
//! the platform's trust roots, the versions `om-server`'s relay already locks.
//!
//! What it does: writes `METHOD PATH HTTP/1.1` with `Host`, `Content-Type`
//! (when there is a body), `Content-Length`, `Connection: close` and at most
//! one key header; reads the status line, the headers and a body framed by
//! `Content-Length`, by `chunked`, or by the end of the stream; refuses a
//! body over the caller's bound. No redirect is followed, no proxy is used,
//! no cookie is kept, nothing is retried here.
//!
//! What an error says: the endpoint's host and port, the step that failed and
//! the system's words for it. Never a header, a body or a key: every text
//! passes through [`crate::endpoint::scrub`].

use crate::endpoint::{scrub, Endpoint, Secret};
use om_ir::OmError;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::time::Duration;

/// How a call is made: the endpoint, the key header, the time limit and the
/// trust roots added to the platform's.
pub struct Client {
    endpoint: Endpoint,
    key: Option<(String, Secret)>,
    timeout: Duration,
    #[cfg(feature = "tls")]
    tls: Option<std::sync::Arc<rustls::ClientConfig>>,
}

impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client")
            .field("endpoint", &self.endpoint)
            .field("key", &self.key.as_ref().map(|(h, s)| (h, s.env())))
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

/// One answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Response {
    pub status: u16,
    pub body: Vec<u8>,
}

/// The largest header block read.
const MAX_HEAD: usize = 64 * 1024;

fn refuse(endpoint: &Endpoint, what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!(
        "om-hosted http: {what} (endpoint={}, {detail})",
        endpoint.authority()
    ))
}

/// A header name: an RFC 9110 token, lower case.
fn header_name_ok(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

impl Client {
    /// A client for `endpoint`. `key` is the header that carries the key and
    /// the key; `ca` is a PEM file of roots trusted besides the platform's
    /// (a self-hosted server with its own authority). A `ca` with a plain
    /// endpoint is refused: it would mean nothing.
    pub fn new(
        endpoint: Endpoint,
        key: Option<(String, Secret)>,
        timeout: Duration,
        ca: Option<&Path>,
    ) -> Result<Client, OmError> {
        if let Some((name, _)) = &key {
            if !header_name_ok(name) {
                return Err(refuse(
                    &endpoint,
                    "the key header name is not a lower-case token",
                    format!("len={}", name.len()),
                ));
            }
        }
        if ca.is_some() && !endpoint.tls {
            return Err(refuse(
                &endpoint,
                "a trust root file was given for a plain loopback endpoint",
                "ca=given",
            ));
        }
        #[cfg(feature = "tls")]
        let tls = if endpoint.tls {
            Some(tls_config(&endpoint, ca)?)
        } else {
            None
        };
        #[cfg(not(feature = "tls"))]
        if endpoint.tls {
            // `Endpoint::parse` already refuses this; a hand-built endpoint
            // is refused here too.
            return Err(refuse(&endpoint, "this build has no TLS", "feature=tls"));
        }
        Ok(Client {
            endpoint,
            key,
            timeout,
            #[cfg(feature = "tls")]
            tls,
        })
    }

    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// The key, for scrubbing a caller's own error texts.
    pub fn secret(&self) -> Option<&Secret> {
        self.key.as_ref().map(|(_, s)| s)
    }

    /// The exact bytes of a request (headers and body), as they go on the
    /// wire. The key header is written last and only here.
    fn request_bytes(&self, method: &str, path: &str, body: Option<&[u8]>) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(method.as_bytes());
        out.push(b' ');
        out.extend_from_slice(self.endpoint.prefix.as_bytes());
        out.extend_from_slice(path.as_bytes());
        out.extend_from_slice(b" HTTP/1.1\r\nHost: ");
        out.extend_from_slice(self.endpoint.authority().as_bytes());
        out.extend_from_slice(b"\r\nConnection: close\r\nAccept: application/json\r\n");
        if let Some(b) = body {
            out.extend_from_slice(b"Content-Type: application/json\r\n");
            out.extend_from_slice(format!("Content-Length: {}\r\n", b.len()).as_bytes());
        } else if method != "GET" {
            out.extend_from_slice(b"Content-Length: 0\r\n");
        }
        if let Some((name, secret)) = &self.key {
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(b": ");
            out.extend_from_slice(secret.value().as_bytes());
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(b"\r\n");
        if let Some(b) = body {
            out.extend_from_slice(b);
        }
        out
    }

    /// One request. `path` starts with `/` and is appended to the prefix.
    /// `max_body` bounds the answer's body.
    pub fn call(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
        max_body: usize,
    ) -> Result<Response, OmError> {
        if !path.starts_with('/')
            || !path
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"/._-?=&%".contains(&b))
        {
            return Err(refuse(
                &self.endpoint,
                "a request path holds a character this client does not send",
                format!("len={}", path.len()),
            ));
        }
        let bytes = self.request_bytes(method, path, body);
        let stream = self.connect()?;
        let result = match stream {
            Conn::Plain(mut s) => exchange(&mut s, &bytes, max_body),
            #[cfg(feature = "tls")]
            Conn::Tls(mut s) => exchange(&mut *s, &bytes, max_body),
        };
        result.map_err(|what| {
            OmError::Refused(scrub(
                self.secret(),
                format!(
                    "om-hosted http: {what} (endpoint={}, method={method})",
                    self.endpoint.authority()
                ),
            ))
        })
    }

    fn connect(&self) -> Result<Conn, OmError> {
        let ep = &self.endpoint;
        let addrs: Vec<_> = (ep.host.as_str(), ep.port)
            .to_socket_addrs()
            .map_err(|e| refuse(ep, "the host does not resolve", format!("error=\"{e}\"")))?
            .collect();
        if !ep.tls && !addrs.iter().all(|a| a.ip().is_loopback()) {
            return Err(refuse(
                ep,
                "a plain endpoint resolved to an address that is not loopback",
                "rule=tls",
            ));
        }
        let mut last = None;
        let mut tcp = None;
        for a in &addrs {
            match TcpStream::connect_timeout(a, self.timeout) {
                Ok(s) => {
                    tcp = Some(s);
                    break;
                }
                Err(e) => last = Some(e),
            }
        }
        let Some(tcp) = tcp else {
            return Err(refuse(
                ep,
                "cannot connect",
                format!(
                    "error=\"{}\"",
                    last.map_or("no address".to_string(), |e| e.to_string())
                ),
            ));
        };
        tcp.set_read_timeout(Some(self.timeout))
            .and_then(|()| tcp.set_write_timeout(Some(self.timeout)))
            .map_err(|e| refuse(ep, "cannot set the time limit", format!("error=\"{e}\"")))?;
        let _ = tcp.set_nodelay(true);
        #[cfg(feature = "tls")]
        if let Some(config) = &self.tls {
            let name = rustls::pki_types::ServerName::try_from(ep.host.clone()).map_err(|e| {
                refuse(
                    ep,
                    "the host is not a TLS server name",
                    format!("error=\"{e}\""),
                )
            })?;
            let conn = rustls::ClientConnection::new(config.clone(), name)
                .map_err(|e| refuse(ep, "TLS setup failed", format!("error=\"{e}\"")))?;
            return Ok(Conn::Tls(Box::new(rustls::StreamOwned::new(conn, tcp))));
        }
        Ok(Conn::Plain(tcp))
    }
}

enum Conn {
    Plain(TcpStream),
    #[cfg(feature = "tls")]
    Tls(Box<rustls::StreamOwned<rustls::ClientConnection, TcpStream>>),
}

#[cfg(feature = "tls")]
fn tls_config(
    ep: &Endpoint,
    ca: Option<&Path>,
) -> Result<std::sync::Arc<rustls::ClientConfig>, OmError> {
    use rustls::pki_types::pem::PemObject;
    use rustls::pki_types::CertificateDer;
    let mut roots = rustls::RootCertStore::empty();
    let found = rustls_native_certs::load_native_certs();
    for cert in found.certs {
        // A platform root this build cannot read is skipped; none at all is
        // refused below.
        let _ = roots.add(cert);
    }
    if let Some(path) = ca {
        let bytes = std::fs::read(path).map_err(|e| {
            refuse(
                ep,
                "cannot read the trust root file",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
        let mut added = 0usize;
        for cert in CertificateDer::pem_slice_iter(&bytes) {
            let cert = cert.map_err(|e| {
                refuse(
                    ep,
                    "the trust root file is not PEM certificates",
                    format!("path={}, error=\"{e:?}\"", path.display()),
                )
            })?;
            roots.add(cert).map_err(|e| {
                refuse(
                    ep,
                    "a certificate in the trust root file is refused",
                    format!("path={}, error=\"{e}\"", path.display()),
                )
            })?;
            added += 1;
        }
        if added == 0 {
            return Err(refuse(
                ep,
                "the trust root file holds no certificate",
                format!("path={}", path.display()),
            ));
        }
    }
    if roots.is_empty() {
        return Err(refuse(
            ep,
            "no trust roots: the platform gave none and no --ca file was given",
            format!("platform_errors={}", found.errors.len()),
        ));
    }
    let provider = std::sync::Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| refuse(ep, "TLS setup failed", format!("error=\"{e}\"")))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(std::sync::Arc::new(config))
}

/// Writes `request` and reads one answer. The error is a short text without
/// any byte of the request or the answer.
fn exchange<S: Read + Write>(
    s: &mut S,
    request: &[u8],
    max_body: usize,
) -> Result<Response, String> {
    s.write_all(request)
        .and_then(|()| s.flush())
        .map_err(|e| format!("cannot send the request (error=\"{e}\")"))?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let head_end = loop {
        if let Some(i) = find(&buf, b"\r\n\r\n") {
            break i;
        }
        if buf.len() > MAX_HEAD {
            return Err(format!(
                "the answer's header is longer than {MAX_HEAD} bytes"
            ));
        }
        let n = read_some(s, &mut chunk)?;
        if n == 0 {
            return Err("the connection closed before the answer's header ended".to_string());
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = std::str::from_utf8(&buf[..head_end])
        .map_err(|_| "the answer's header is not UTF-8".to_string())?;
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let mut parts = status_line.splitn(3, ' ');
    let version = parts.next().unwrap_or("");
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err("the answer is not HTTP/1.x".to_string());
    }
    let status: u16 = parts
        .next()
        .and_then(|c| c.parse().ok())
        .filter(|c| (100..=599).contains(c))
        .ok_or_else(|| "the answer's status code is not a number".to_string())?;
    let mut length: Option<usize> = None;
    let mut chunked = false;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            return Err("an answer header line has no ':'".to_string());
        };
        let value = value.trim();
        if name.eq_ignore_ascii_case("content-length") {
            let n: usize = value
                .parse()
                .map_err(|_| "the answer's Content-Length is not a number".to_string())?;
            if length.is_some_and(|l| l != n) {
                return Err("the answer has two different Content-Length headers".to_string());
            }
            length = Some(n);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            if value.eq_ignore_ascii_case("chunked") {
                chunked = true;
            } else {
                return Err("the answer's Transfer-Encoding is not chunked".to_string());
            }
        }
    }
    let mut rest = buf[head_end + 4..].to_vec();
    let body = if chunked {
        read_chunked(s, rest, max_body)?
    } else if let Some(n) = length {
        if n > max_body {
            return Err(format!(
                "the answer's body is over the bound (bytes={n}, bound={max_body})"
            ));
        }
        while rest.len() < n {
            let got = read_some(s, &mut chunk)?;
            if got == 0 {
                return Err("the connection closed inside the answer's body".to_string());
            }
            rest.extend_from_slice(&chunk[..got]);
        }
        rest.truncate(n);
        rest
    } else {
        loop {
            if rest.len() > max_body {
                return Err(format!(
                    "the answer's body is over the bound (bound={max_body})"
                ));
            }
            let got = read_some(s, &mut chunk)?;
            if got == 0 {
                break rest;
            }
            rest.extend_from_slice(&chunk[..got]);
        }
    };
    Ok(Response { status, body })
}

fn read_some<S: Read>(s: &mut S, chunk: &mut [u8]) -> Result<usize, String> {
    loop {
        match s.read(chunk) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            // A TLS peer that closes without close_notify after the whole
            // body was framed is handled by the framing; here it ends a read.
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(0),
            Err(e) => return Err(format!("cannot read the answer (error=\"{e}\")")),
        }
    }
}

fn read_chunked<S: Read>(s: &mut S, mut buf: Vec<u8>, max_body: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut fill = |buf: &mut Vec<u8>, s: &mut S| -> Result<(), String> {
        let n = read_some(s, &mut chunk)?;
        if n == 0 {
            return Err("the connection closed inside a chunked body".to_string());
        }
        buf.extend_from_slice(&chunk[..n]);
        Ok(())
    };
    loop {
        let line_end = loop {
            if let Some(i) = find(&buf, b"\r\n") {
                break i;
            }
            fill(&mut buf, s)?;
        };
        let size_text = std::str::from_utf8(&buf[..line_end])
            .map_err(|_| "a chunk size is not UTF-8".to_string())?;
        let size_text = size_text.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_text, 16)
            .map_err(|_| "a chunk size is not hexadecimal".to_string())?;
        buf.drain(..line_end + 2);
        if size == 0 {
            return Ok(out);
        }
        if out.len() + size > max_body {
            return Err(format!(
                "the answer's body is over the bound (bound={max_body})"
            ));
        }
        while buf.len() < size + 2 {
            fill(&mut buf, s)?;
        }
        if &buf[size..size + 2] != b"\r\n" {
            return Err("a chunk does not end with CRLF".to_string());
        }
        out.extend_from_slice(&buf[..size]);
        buf.drain(..size + 2);
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ByteWire {
        input: std::io::Cursor<Vec<u8>>,
        written: Vec<u8>,
    }
    impl Read for ByteWire {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            // One byte at a time: every framing path is crossed by a read
            // boundary.
            let n = b.len().min(1);
            self.input.read(&mut b[..n])
        }
    }
    impl Write for ByteWire {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.written.extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    fn run(answer: &[u8], max: usize) -> Result<Response, String> {
        let mut f = ByteWire {
            input: std::io::Cursor::new(answer.to_vec()),
            written: Vec::new(),
        };
        exchange(&mut f, b"GET / HTTP/1.1\r\n\r\n", max)
    }

    #[test]
    fn the_three_framings_read_the_same_body() {
        let a = run(
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhelloEXTRA",
            100,
        )
        .unwrap();
        let b = run(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhe\r\n3;x=y\r\nllo\r\n0\r\n\r\n",
            100,
        )
        .unwrap();
        let c = run(b"HTTP/1.0 200 OK\r\n\r\nhello", 100).unwrap();
        for r in [&a, &b, &c] {
            assert_eq!((r.status, r.body.as_slice()), (200, &b"hello"[..]));
        }
    }

    #[test]
    fn malformed_answers_are_refused() {
        for (answer, why) in [
            (&b"SMTP 220\r\n\r\n"[..], "not HTTP"),
            (b"HTTP/1.1 abc\r\n\r\n", "status code"),
            (
                b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nshort",
                "closed inside",
            ),
            (
                b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab",
                "two different",
            ),
            (
                b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n",
                "over the bound",
            ),
            (
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\n",
                "not chunked",
            ),
            (
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
                "hexadecimal",
            ),
            (b"HTTP/1.1 200 OK\r\nnocolon\r\n\r\n", "no ':'"),
        ] {
            let e = run(answer, 100).unwrap_err();
            assert!(e.contains(why), "{e} / {why}");
        }
    }

    #[test]
    fn the_key_header_is_written_once_and_last() {
        let ep = Endpoint::parse("http://127.0.0.1:9/pre", "--url").unwrap();
        let secret = crate::endpoint::tests_secret("K_ENV", "abc123");
        let c = Client::new(
            ep,
            Some(("api-key".into(), secret)),
            Duration::from_secs(1),
            None,
        )
        .unwrap();
        let bytes = c.request_bytes("POST", "/x", Some(b"{}"));
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.starts_with("POST /pre/x HTTP/1.1\r\nHost: 127.0.0.1:9\r\n"));
        assert_eq!(text.matches("abc123").count(), 1);
        assert!(text.ends_with("api-key: abc123\r\n\r\n{}"), "{text}");
        let debug = format!("{c:?}");
        assert!(!debug.contains("abc123"), "{debug}");
        assert!(Client::new(
            Endpoint::parse("http://127.0.0.1:9", "--url").unwrap(),
            Some(("Bad Header".into(), crate::endpoint::tests_secret("K", "v"))),
            Duration::from_secs(1),
            None
        )
        .is_err());
    }

    /// The connect-time rule holds on its own: an endpoint that reached the
    /// client without `Endpoint::parse` (a name that resolved to loopback at
    /// parse time and to another address at connect) is refused before any
    /// byte is sent. 192.0.2.1 is TEST-NET-1 (RFC 5737), never routed.
    #[test]
    fn a_plain_endpoint_off_loopback_is_refused_at_connect() {
        let ep = Endpoint {
            tls: false,
            host: "192.0.2.1".into(),
            port: 9,
            prefix: String::new(),
        };
        let c = Client::new(ep, None, Duration::from_millis(200), None).unwrap();
        let why = c.call("GET", "/x", None, 1024).unwrap_err().to_string();
        assert!(
            why.contains("resolved to an address that is not loopback"),
            "{why}"
        );
        assert!(why.contains("rule=tls"), "{why}");
    }
}
