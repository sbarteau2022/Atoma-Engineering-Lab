//! A small blocking HTTP/1.1 client over `std::net::TcpStream`.
//!
//! Provenance: written in this repository (the model edge, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the contract
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03). No source
//! file is carried.
//!
//! The harness brief is to add no dependency, and no HTTP client crate is
//! one of this crate's own, so this is the client: one request on one
//! connection, `Connection: close`, plain `http` only. It does exactly what talking to an OpenAI-compatible server on the
//! same machine or the same network needs, and refuses the rest by name.
//!
//! The response reader (status line, headers, the three framings, the
//! deadline) is `om_hosted::http1`, the one reader of both edges since
//! packet LIB-PORT (2026-12-21); it was written here and moved there
//! unchanged in what it accepts. This module keeps the URL, the connection
//! and the request's bytes, and gives the reader's types under their old
//! names.
//!
//! # What it does
//!
//! - `POST` with a body and `GET`. This module writes `Host`,
//!   `Connection: close` and `Accept: application/json`, and with a body
//!   `Content-Type: application/json` and `Content-Length`, then the caller's
//!   extra headers (the bearer token among them). No `Expect`, no compression
//!   asked for.
//! - One wall budget for the whole exchange (connect, write, read). The
//!   deadline is re-applied to the socket before every read, so a server that
//!   sends one byte at a time cannot stretch it.
//! - The status line and the headers are parsed strictly: a bad status line, a
//!   header with no colon, a folded header, a repeated `Content-Length` with
//!   two values, or `Transfer-Encoding` beside `Content-Length` is a
//!   [`HttpError::Protocol`].
//! - The body is framed by `Transfer-Encoding: chunked` (chunk sizes in hex,
//!   extensions ignored, trailers read and dropped), by `Content-Length`, or,
//!   with neither, by the end of the connection. A body that ends before its
//!   framing says it should is [`HttpError::Cut`], never a short success.
//! - A header section over 64 KiB, or a body over the caller's bound, is
//!   [`HttpError::TooLarge`].
//!
//! # What it does not do (stated limits)
//!
//! No TLS (a URL that is not `http://` is refused), no redirects (a 3xx is
//! returned as a response), no keep-alive or pipelining, no proxies, no
//! `Content-Encoding` (a response that has one other than `identity` is a
//! protocol refusal), no 1xx interim responses (refused). Name resolution is
//! the operating system's, through `ToSocketAddrs`; each address is tried in
//! order within the deadline.

use om_hosted::http1::{read_response_timed, write_all, Deadline};
pub use om_hosted::http1::{Arrivals, HttpError, Response, MAX_HEADER_BYTES};
use std::fmt;
use std::io::ErrorKind;
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

/// A parsed `http://host[:port]/path` URL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Url {
    /// Without the brackets of an IPv6 address.
    pub host: String,
    pub port: u16,
    /// The request target: a path (starting with `/`), with any query.
    pub path: String,
}

impl Url {
    /// `http://host[:port][/path]`. Anything else is refused: another scheme
    /// (`https` included, there is no TLS here), user information, a missing
    /// or empty host, a port that is not 1 ..= 65535, a space or control
    /// character.
    pub fn parse(text: &str) -> Result<Url, HttpError> {
        let bad = |why: &str| HttpError::Url(format!("{why} (url={text:?})"));
        let rest = text
            .strip_prefix("http://")
            .ok_or_else(|| bad("only http:// URLs are supported, there is no TLS"))?;
        if rest.chars().any(|c| c.is_control() || c == ' ') {
            return Err(bad("the URL holds a space or a control character"));
        }
        let (authority, path) = match rest.find('/') {
            Some(at) => (&rest[..at], &rest[at..]),
            None => (rest, "/"),
        };
        if authority.contains('@') {
            return Err(bad("user information in a URL is not supported"));
        }
        let (host, port) = if let Some(inner) = authority.strip_prefix('[') {
            let end = inner
                .find(']')
                .ok_or_else(|| bad("an IPv6 host has no closing bracket"))?;
            let host = &inner[..end];
            let after = &inner[end + 1..];
            let port = match after.strip_prefix(':') {
                Some(p) => Some(p),
                None if after.is_empty() => None,
                None => return Err(bad("text after an IPv6 host")),
            };
            (host, port)
        } else {
            match authority.rsplit_once(':') {
                Some((h, p)) => (h, Some(p)),
                None => (authority, None),
            }
        };
        if host.is_empty() {
            return Err(bad("the host is empty"));
        }
        let port = match port {
            None => 80,
            Some(p) => match p.parse::<u16>() {
                Ok(n) if n >= 1 => n,
                _ => return Err(bad("the port is not 1 to 65535")),
            },
        };
        Ok(Url {
            host: host.to_string(),
            port,
            path: path.to_string(),
        })
    }

    /// The `host:port` this URL is reached at.
    pub fn authority(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    /// The same host and port with another request target.
    pub fn with_path(&self, path: &str) -> Url {
        Url {
            host: self.host.clone(),
            port: self.port,
            path: path.to_string(),
        }
    }
}

impl fmt::Display for Url {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "http://{}{}", self.authority(), self.path)
    }
}

fn connect(url: &Url, deadline: &Deadline) -> Result<TcpStream, HttpError> {
    let addrs: Vec<SocketAddr> = (url.host.as_str(), url.port)
        .to_socket_addrs()
        .map_err(|e| HttpError::Connect(format!("cannot resolve {}: {e}", url.authority())))?
        .collect();
    if addrs.is_empty() {
        return Err(HttpError::Connect(format!(
            "no address for {}",
            url.authority()
        )));
    }
    let mut last = String::new();
    for addr in addrs {
        let left = deadline.left()?;
        match TcpStream::connect_timeout(&addr, left) {
            Ok(stream) => return Ok(stream),
            Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                return Err(HttpError::TimedOut)
            }
            Err(e) => last = format!("{addr}: {e}"),
        }
    }
    Err(HttpError::Connect(last))
}

fn exchange(
    method: &str,
    url: &Url,
    extra: &[(String, String)],
    body: Option<&[u8]>,
    wall: Duration,
    max_body: usize,
    when: &mut Arrivals,
) -> Result<Response, HttpError> {
    let deadline = Deadline::after(wall);
    let mut stream = connect(url, &deadline)?;
    let mut head = format!(
        "{method} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nAccept: application/json\r\n",
        url.path,
        url.authority()
    );
    if let Some(body) = body {
        head.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        ));
    }
    for (name, value) in extra {
        if name.contains(['\r', '\n', ':']) || value.contains(['\r', '\n']) {
            return Err(HttpError::Url(format!(
                "a request header holds a control character (name={name:?})"
            )));
        }
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    let mut bytes = head.into_bytes();
    if let Some(body) = body {
        bytes.extend_from_slice(body);
    }
    write_all(&mut stream, &bytes, &deadline)?;
    read_response_timed(&mut stream, &deadline, max_body, true, when)
}

/// `POST url` with a JSON body; `when` says when the answer came.
pub fn post(
    url: &Url,
    extra_headers: &[(String, String)],
    body: &[u8],
    wall: Duration,
    max_body: usize,
    when: &mut Arrivals,
) -> Result<Response, HttpError> {
    exchange("POST", url, extra_headers, Some(body), wall, max_body, when)
}

/// `GET url`.
pub fn get(
    url: &Url,
    extra_headers: &[(String, String)],
    wall: Duration,
    max_body: usize,
) -> Result<Response, HttpError> {
    exchange(
        "GET",
        url,
        extra_headers,
        None,
        wall,
        max_body,
        &mut Arrivals::default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_are_parsed_strictly() {
        assert_eq!(
            Url::parse("http://127.0.0.1:8080/v1/x?y=1").unwrap(),
            Url {
                host: "127.0.0.1".into(),
                port: 8080,
                path: "/v1/x?y=1".into()
            }
        );
        let u = Url::parse("http://localhost").unwrap();
        assert_eq!((u.port, u.path.as_str()), (80, "/"));
        let u = Url::parse("http://[::1]:9000/a").unwrap();
        assert_eq!((u.host.as_str(), u.port), ("::1", 9000));
        assert_eq!(u.authority(), "[::1]:9000");
        for bad in [
            "https://x/",
            "ftp://x",
            "x",
            "http://",
            "http://:80/",
            "http://u@h/",
            "http://h:0/",
            "http://h:65536/",
            "http://h:x/",
            "http://h/a b",
            "http://[::1/",
            "http://[::1]x/",
        ] {
            assert!(Url::parse(bad).is_err(), "{bad} was accepted");
        }
    }
}
