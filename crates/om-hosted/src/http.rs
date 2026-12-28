//! A small blocking HTTP/1.1 client for the hosted edge: one request per
//! connection, over TLS for every host that is not loopback.
//!
//! Provenance: written in this repository (2026-12-20). No HTTP client crate
//! is in the workspace's lock file. TLS is rustls 0.23 with the aws-lc-rs
//! provider and the platform's trust roots, the versions `om-server`'s relay
//! already locks. Until packet LIB-PORT (2026-12-21) this file held a second
//! response reader of its own, looser than the model edge's; the answer is
//! now read by [`crate::http1`], the one reader of both edges.
//!
//! What it does: writes `METHOD PATH HTTP/1.1` with `Host`, `Content-Type`
//! (when there is a body), `Content-Length`, `Connection: close` and at most
//! one key header; the answer is read by [`crate::http1::read_response`]
//! (strict status line and headers, a body framed by `Content-Length`, by
//! `chunked`, or by the end of the stream, refused over the caller's bound).
//! No redirect is followed, no proxy is used, no cookie is kept, nothing is
//! retried here.
//!
//! The time limit: `timeout` bounds each connection attempt, and then one
//! wall budget of `timeout` bounds the TLS handshake, the request's write and
//! the whole answer's read together (before LIB-PORT it bounded each read on
//! its own, so a server sending a byte at a time could stretch it).
//!
//! What an error says: the endpoint's host and port, the step that failed and
//! the system's words for it. Never a header, a body or a key: every text
//! passes through `endpoint::scrub`. [`Client::try_call`] also says
//! which kind of failure it was ([`Fault`]).

use crate::endpoint::{scrub, Endpoint, Secret};
use crate::http1::{self, Deadline, HttpError};
use om_ir::OmError;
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

pub use crate::http1::Response;

/// Which kind of failure a call had. The text beside it says the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// No answer came: the host did not resolve, no connection was made,
    /// the connection broke or ended early, or the time limit passed.
    Unreachable,
    /// The TLS rule refused the connection: a plain endpoint resolved to an
    /// address that is not loopback, the host is not a server name, or the
    /// handshake failed (a certificate the trust roots do not cover
    /// included).
    Tls,
    /// An answer came that is not HTTP/1.1 as [`crate::http1`] reads it.
    BadAnswer,
    /// The answer's body passed the caller's bound.
    TooLarge,
    /// The call was not made: its path holds a character this client does
    /// not send.
    NotSent,
}

/// A call that failed: its kind and its words (scrubbed of the key).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallError {
    pub fault: Fault,
    /// The answer's status, when its head came before the failure.
    pub status: Option<u16>,
    pub text: String,
}

impl From<CallError> for OmError {
    fn from(e: CallError) -> OmError {
        OmError::Refused(e.text)
    }
}

fn refuse(endpoint: &Endpoint, what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(refuse_text(endpoint, what, detail))
}

fn refuse_text(endpoint: &Endpoint, what: &str, detail: impl std::fmt::Display) -> String {
    format!(
        "om-hosted http: {what} (endpoint={}, {detail})",
        endpoint.authority()
    )
}

/// The kind of a failure of the reader.
fn fault_of(e: &HttpError) -> Fault {
    match e {
        HttpError::Url(_) => Fault::NotSent,
        HttpError::Connect(_) | HttpError::Io(_) | HttpError::TimedOut | HttpError::Cut(_) => {
            Fault::Unreachable
        }
        HttpError::Protocol(_) => Fault::BadAnswer,
        HttpError::TooLarge(_) => Fault::TooLarge,
    }
}

/// The headers this client writes itself.
const OWN_HEADERS: [&str; 4] = ["host", "connection", "content-type", "content-length"];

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
            if !header_name_ok(name) || OWN_HEADERS.contains(&name.as_str()) {
                return Err(refuse(
                    &endpoint,
                    "the key header name is not a lower-case token of its own",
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
    fn request_bytes(
        &self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<&[u8]>,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(method.as_bytes());
        out.push(b' ');
        if self.endpoint.prefix.is_empty() && path.is_empty() {
            out.push(b'/');
        }
        out.extend_from_slice(self.endpoint.prefix.as_bytes());
        out.extend_from_slice(path.as_bytes());
        out.extend_from_slice(b" HTTP/1.1\r\nHost: ");
        out.extend_from_slice(self.endpoint.authority().as_bytes());
        out.extend_from_slice(b"\r\nConnection: close\r\n");
        if !headers.iter().any(|(n, _)| *n == "accept") {
            out.extend_from_slice(b"Accept: application/json\r\n");
        }
        for (name, value) in headers {
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(b": ");
            out.extend_from_slice(value.as_bytes());
            out.extend_from_slice(b"\r\n");
        }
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
        Ok(self.try_call(method, path, body, max_body)?)
    }

    /// [`Self::call`], with the kind of a failure beside its words.
    pub fn try_call(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
        max_body: usize,
    ) -> Result<Response, CallError> {
        self.try_exchange(method, path, &[], body, max_body, self.timeout)
    }

    /// One request with headers of the caller's (the MCP edge: `accept`,
    /// `mcp-session-id`, `mcp-protocol-version`) and a time limit of its
    /// own. A header name is a lower-case token and is not one this client
    /// writes itself (`host`, `connection`, `content-type`,
    /// `content-length`, the key header); a value is visible ASCII and
    /// spaces. Anything else is not sent ([`Fault::NotSent`]).
    pub fn try_exchange(
        &self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<&[u8]>,
        max_body: usize,
        timeout: Duration,
    ) -> Result<Response, CallError> {
        let ep = &self.endpoint;
        let failed = |fault: Fault, text: String| CallError {
            fault,
            status: None,
            text: scrub(self.secret(), text),
        };
        // An empty path is the endpoint's own path (the MCP edge posts to
        // the URL it was given, not below it).
        if !(path.is_empty() || path.starts_with('/'))
            || !path
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"/._-?=&%".contains(&b))
        {
            return Err(failed(
                Fault::NotSent,
                refuse_text(
                    ep,
                    "a request path holds a character this client does not send",
                    format!("len={}", path.len()),
                ),
            ));
        }
        let key_name = self.key.as_ref().map(|(n, _)| n.as_str());
        for (name, value) in headers {
            let name_ok =
                header_name_ok(name) && !OWN_HEADERS.contains(name) && Some(*name) != key_name;
            let value_ok = value.bytes().all(|b| (0x20..0x7f).contains(&b));
            if !name_ok || !value_ok || headers.iter().filter(|(n, _)| n == name).count() > 1 {
                return Err(failed(
                    Fault::NotSent,
                    refuse_text(
                        ep,
                        "a request header is not one this client sends",
                        format!("name={name:?}, value_len={}", value.len()),
                    ),
                ));
            }
        }
        if timeout.is_zero() {
            return Err(failed(
                Fault::NotSent,
                refuse_text(ep, "the time limit is zero", "timeout=0"),
            ));
        }
        let bytes = self.request_bytes(method, path, headers, body);
        let (mut conn, deadline) = self
            .connect(timeout)
            .map_err(|(fault, text)| failed(fault, text))?;
        let wire = conn.wire();
        let mut when = http1::Arrivals::default();
        http1::write_all(wire, &bytes, &deadline)
            .and_then(|()| http1::read_response_timed(wire, &deadline, max_body, true, &mut when))
            .map_err(|e| CallError {
                status: when.status,
                ..failed(
                    fault_of(&e),
                    format!(
                        "om-hosted http: {e} (endpoint={}, method={method})",
                        ep.authority()
                    ),
                )
            })
    }

    /// The connection, any TLS handshake done, and the deadline of the
    /// exchange on it.
    fn connect(&self, timeout: Duration) -> Result<(Conn, Deadline), (Fault, String)> {
        let ep = &self.endpoint;
        let addrs: Vec<_> = (ep.host.as_str(), ep.port)
            .to_socket_addrs()
            .map_err(|e| {
                (
                    Fault::Unreachable,
                    refuse_text(ep, "the host does not resolve", format!("error=\"{e}\"")),
                )
            })?
            .collect();
        if !ep.tls && !addrs.iter().all(|a| a.ip().is_loopback()) {
            return Err((
                Fault::Tls,
                refuse_text(
                    ep,
                    "a plain endpoint resolved to an address that is not loopback",
                    "rule=tls",
                ),
            ));
        }
        let mut last = None;
        let mut tcp = None;
        // One limit for all the addresses of a name.
        let dial = Deadline::after(timeout);
        for a in &addrs {
            let Ok(left) = dial.left() else { break };
            match TcpStream::connect_timeout(a, left) {
                Ok(s) => {
                    tcp = Some(s);
                    break;
                }
                Err(e) => last = Some(e),
            }
        }
        let Some(tcp) = tcp else {
            return Err((
                Fault::Unreachable,
                refuse_text(
                    ep,
                    "cannot connect",
                    format!(
                        "error=\"{}\"",
                        last.map_or("no address".to_string(), |e| e.to_string())
                    ),
                ),
            ));
        };
        let _ = tcp.set_nodelay(true);
        let deadline = Deadline::after(timeout);
        #[cfg(feature = "tls")]
        if let Some(config) = &self.tls {
            let tls = |what: &str, e: &dyn std::fmt::Display| {
                (Fault::Tls, refuse_text(ep, what, format!("error=\"{e}\"")))
            };
            let name = rustls::pki_types::ServerName::try_from(ep.host.clone())
                .map_err(|e| tls("the host is not a TLS server name", &e))?;
            let mut conn = rustls::ClientConnection::new(config.clone(), name)
                .map_err(|e| tls("TLS setup failed", &e))?;
            let mut sock = http1::Timed::new(tcp, &deadline);
            // The handshake is done here, before any byte of the request,
            // so that a certificate the roots do not cover is a TLS refusal
            // by kind and not a write that failed.
            while conn.is_handshaking() {
                conn.complete_io(&mut sock).map_err(|e| match e.kind() {
                    std::io::ErrorKind::InvalidData => tls("the TLS handshake failed", &e),
                    _ => (
                        Fault::Unreachable,
                        refuse_text(
                            ep,
                            "the TLS handshake did not finish",
                            format!("error=\"{e}\""),
                        ),
                    ),
                })?;
            }
            return Ok((
                Conn::Tls(Box::new(rustls::StreamOwned::new(conn, sock))),
                deadline,
            ));
        }
        Ok((Conn::Plain(tcp), deadline))
    }
}

enum Conn {
    Plain(TcpStream),
    #[cfg(feature = "tls")]
    Tls(Box<rustls::StreamOwned<rustls::ClientConnection, http1::Timed>>),
}

#[cfg(feature = "tls")]
impl http1::Wire for rustls::StreamOwned<rustls::ClientConnection, http1::Timed> {
    fn read_within(&mut self, limit: Duration) -> std::io::Result<()> {
        self.sock.read_within(limit)
    }

    fn write_within(&mut self, limit: Duration) -> std::io::Result<()> {
        self.sock.write_within(limit)
    }
}

impl Conn {
    /// The connection as the one reader's wire.
    fn wire(&mut self) -> &mut dyn http1::Wire {
        match self {
            Conn::Plain(s) => s,
            #[cfg(feature = "tls")]
            Conn::Tls(s) => &mut **s,
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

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
        let bytes = c.request_bytes("POST", "/x", &[], Some(b"{}"));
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

    /// Packet MCP-HTTP: the caller's headers go after the client's own, an
    /// `accept` of the caller's replaces the default one, and a header the
    /// client writes itself, a folded value or a repeated name is not sent.
    #[test]
    fn caller_headers_are_written_and_checked() {
        let ep = Endpoint::parse("http://127.0.0.1:9/mcp", "--mcp-url").unwrap();
        let c = Client::new(ep, None, Duration::from_secs(1), None).unwrap();
        let h = [
            ("accept", "application/json, text/event-stream"),
            ("mcp-session-id", "s-1"),
        ];
        let text = String::from_utf8(c.request_bytes("POST", "", &h, Some(b"{}"))).unwrap();
        assert!(text.starts_with("POST /mcp HTTP/1.1\r\n"), "{text}");
        assert_eq!(text.matches("ccept:").count(), 1, "{text}");
        assert!(text.contains("accept: application/json, text/event-stream\r\n"));
        assert!(text.contains("mcp-session-id: s-1\r\n"));
        let bad: [&[(&str, &str)]; 4] = [
            &[("host", "x")],
            &[("mcp-session-id", "a\r\nb: c")],
            &[("Accept", "x")],
            &[("a", "1"), ("a", "2")],
        ];
        for headers in bad {
            let e = c
                .try_exchange("POST", "", headers, None, 10, Duration::from_secs(1))
                .unwrap_err();
            assert_eq!(e.fault, Fault::NotSent, "{headers:?}: {}", e.text);
        }
    }

    /// The key never goes under the name of a header this client writes.
    #[test]
    fn the_key_header_is_not_one_the_client_writes_itself() {
        for name in ["host", "connection", "content-type", "content-length"] {
            let ep = Endpoint::parse("http://127.0.0.1:9", "--url").unwrap();
            let key = crate::endpoint::tests_secret("K", "v");
            let c = Client::new(ep, Some((name.into(), key)), Duration::from_secs(1), None);
            assert!(c.is_err(), "{name}");
        }
    }
}
