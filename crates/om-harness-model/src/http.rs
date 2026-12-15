//! A small blocking HTTP/1.1 client over `std::net::TcpStream`.
//!
//! Provenance: written in this repository (the model edge, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the contract
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03). No source
//! file is carried.
//!
//! The workspace's lock file holds no HTTP client crate (only server-side
//! `hyper`), and the harness brief is to add no dependency, so this is the
//! client: one request on one connection, `Connection: close`, plain `http`
//! only. It does exactly what talking to an OpenAI-compatible server on the
//! same machine or the same network needs, and refuses the rest by name.
//!
//! # What it does
//!
//! - `POST` with a body and `GET`, `Host`, `Content-Length` and
//!   `Connection: close` headers written by this module, plus the caller's
//!   extra headers (the bearer token). No `Expect`, no compression asked for.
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

use std::fmt;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

/// The most bytes of status line and headers a response may have.
pub const MAX_HEADER_BYTES: usize = 64 * 1024;

/// A parsed `http://host[:port]/path` URL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Url {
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

/// Why an exchange failed. Each is a typed fact about the connection, not a
/// string to be matched.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HttpError {
    /// The URL is not one this client can use.
    Url(String),
    /// The connection could not be made.
    Connect(String),
    /// The connection broke while writing or reading.
    Io(String),
    /// The wall budget passed.
    TimedOut,
    /// The other side ended the connection before the message was whole.
    Cut(String),
    /// The other side did not speak HTTP/1.1 as this client reads it.
    Protocol(String),
    /// The header section or the body is over its bound.
    TooLarge(String),
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HttpError::Url(m) => write!(f, "http url: {m}"),
            HttpError::Connect(m) => write!(f, "http connect: {m}"),
            HttpError::Io(m) => write!(f, "http io: {m}"),
            HttpError::TimedOut => write!(f, "http: the wall budget passed"),
            HttpError::Cut(m) => write!(f, "http cut: {m}"),
            HttpError::Protocol(m) => write!(f, "http protocol: {m}"),
            HttpError::TooLarge(m) => write!(f, "http too large: {m}"),
        }
    }
}

impl std::error::Error for HttpError {}

/// What came back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Response {
    pub status: u16,
    /// Header names lower-cased, values trimmed, in the order received.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    /// The value of the header called `name` (lower case), if there is
    /// exactly one; the first if several.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }
}

/// One call's clock.
struct Deadline(Instant);

impl Deadline {
    fn left(&self) -> Result<Duration, HttpError> {
        let now = Instant::now();
        if now >= self.0 {
            return Err(HttpError::TimedOut);
        }
        Ok((self.0 - now).max(Duration::from_millis(1)))
    }
}

fn io_error(e: std::io::Error, doing: &str) -> HttpError {
    match e.kind() {
        ErrorKind::WouldBlock | ErrorKind::TimedOut => HttpError::TimedOut,
        _ => HttpError::Io(format!("{doing}: {e}")),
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

fn write_all(stream: &mut TcpStream, bytes: &[u8], deadline: &Deadline) -> Result<(), HttpError> {
    stream
        .set_write_timeout(Some(deadline.left()?))
        .map_err(|e| io_error(e, "set write timeout"))?;
    stream
        .write_all(bytes)
        .and_then(|()| stream.flush())
        .map_err(|e| io_error(e, "write the request"))
}

/// A buffered reader that re-applies the deadline before every socket read.
struct Reader<'a> {
    stream: &'a mut TcpStream,
    deadline: &'a Deadline,
    buf: Vec<u8>,
    at: usize,
    eof: bool,
}

impl Reader<'_> {
    fn fill(&mut self) -> Result<bool, HttpError> {
        if self.eof {
            return Ok(false);
        }
        if self.at > 0 && self.at == self.buf.len() {
            self.buf.clear();
            self.at = 0;
        }
        self.stream
            .set_read_timeout(Some(self.deadline.left()?))
            .map_err(|e| io_error(e, "set read timeout"))?;
        let mut chunk = [0u8; 8192];
        match self.stream.read(&mut chunk) {
            Ok(0) => {
                self.eof = true;
                Ok(false)
            }
            Ok(n) => {
                self.buf.extend_from_slice(&chunk[..n]);
                Ok(true)
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => Ok(true),
            Err(e) => Err(io_error(e, "read the response")),
        }
    }

    fn available(&self) -> &[u8] {
        &self.buf[self.at..]
    }

    /// A line up to `\r\n` (the terminator not included), at most `max`
    /// bytes. `Ok(None)` is the end of the connection with nothing read.
    fn line(&mut self, max: usize) -> Result<Option<Vec<u8>>, HttpError> {
        loop {
            if let Some(pos) = self.available().windows(2).position(|w| w == b"\r\n") {
                let line = self.available()[..pos].to_vec();
                self.at += pos + 2;
                return Ok(Some(line));
            }
            if self.available().len() > max {
                return Err(HttpError::TooLarge(format!(
                    "a line is longer than {max} bytes"
                )));
            }
            if !self.fill()? {
                return if self.available().is_empty() {
                    Ok(None)
                } else {
                    Err(HttpError::Cut(
                        "the connection ended inside a line".to_string(),
                    ))
                };
            }
        }
    }

    /// Exactly `n` bytes, appended to `out`.
    fn take(&mut self, n: usize, out: &mut Vec<u8>, what: &str) -> Result<(), HttpError> {
        let mut need = n;
        while need > 0 {
            if self.available().is_empty() && !self.fill()? {
                return Err(HttpError::Cut(format!(
                    "the connection ended {need} bytes short of {what}"
                )));
            }
            let take = need.min(self.available().len());
            out.extend_from_slice(&self.available()[..take]);
            self.at += take;
            need -= take;
        }
        Ok(())
    }

    /// Everything until the end of the connection, at most `max` bytes.
    fn rest(&mut self, max: usize, out: &mut Vec<u8>) -> Result<(), HttpError> {
        loop {
            out.extend_from_slice(self.available());
            self.at = self.buf.len();
            if out.len() > max {
                return Err(HttpError::TooLarge(format!(
                    "the body is longer than {max} bytes"
                )));
            }
            if !self.fill()? {
                return Ok(());
            }
        }
    }
}

fn parse_status(line: &[u8]) -> Result<u16, HttpError> {
    let proto = |why: String| HttpError::Protocol(why);
    let text =
        std::str::from_utf8(line).map_err(|_| proto("the status line is not UTF-8".to_string()))?;
    let mut parts = text.splitn(3, ' ');
    let version = parts.next().unwrap_or("");
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(proto(format!(
            "the status line has no HTTP version ({text:?})"
        )));
    }
    let code = parts.next().unwrap_or("");
    if code.len() != 3 || !code.bytes().all(|b| b.is_ascii_digit()) {
        return Err(proto(format!(
            "the status code is not three digits ({text:?})"
        )));
    }
    let status: u16 = code.parse().unwrap_or(0);
    if !(100..=599).contains(&status) {
        return Err(proto(format!(
            "the status code is outside 100 ..= 599 ({text:?})"
        )));
    }
    Ok(status)
}

fn parse_header(line: &[u8]) -> Result<(String, String), HttpError> {
    let proto = HttpError::Protocol;
    if line.first().is_some_and(|b| *b == b' ' || *b == b'\t') {
        return Err(proto("a folded header line".to_string()));
    }
    let text =
        std::str::from_utf8(line).map_err(|_| proto("a header line is not UTF-8".to_string()))?;
    let Some((name, value)) = text.split_once(':') else {
        return Err(proto(format!("a header line has no colon ({text:?})")));
    };
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
    {
        return Err(proto(format!("a header name is not a token ({name:?})")));
    }
    Ok((name.to_ascii_lowercase(), value.trim().to_string()))
}

fn chunked_body(r: &mut Reader<'_>, max: usize) -> Result<Vec<u8>, HttpError> {
    let mut body = Vec::new();
    loop {
        let Some(line) = r.line(1024)? else {
            return Err(HttpError::Cut(
                "the connection ended before the last chunk".to_string(),
            ));
        };
        let text = std::str::from_utf8(&line)
            .map_err(|_| HttpError::Protocol("a chunk size line is not UTF-8".to_string()))?;
        let size_text = text.split(';').next().unwrap_or("").trim();
        if size_text.is_empty()
            || size_text.len() > 8
            || !size_text.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(HttpError::Protocol(format!(
                "a chunk size is not 1 to 8 hex digits ({text:?})"
            )));
        }
        let size = usize::from_str_radix(size_text, 16)
            .map_err(|_| HttpError::Protocol(format!("a chunk size does not parse ({text:?})")))?;
        if size == 0 {
            // Trailers: header lines until an empty one.
            loop {
                match r.line(MAX_HEADER_BYTES)? {
                    Some(l) if l.is_empty() => return Ok(body),
                    Some(_) => {}
                    None => {
                        return Err(HttpError::Cut(
                            "the connection ended inside the trailers".to_string(),
                        ))
                    }
                }
            }
        }
        if body.len() + size > max {
            return Err(HttpError::TooLarge(format!(
                "the body is longer than {max} bytes"
            )));
        }
        r.take(size, &mut body, "a chunk")?;
        match r.line(8)? {
            Some(l) if l.is_empty() => {}
            Some(_) => {
                return Err(HttpError::Protocol(
                    "a chunk is not followed by CRLF".to_string(),
                ))
            }
            None => {
                return Err(HttpError::Cut(
                    "the connection ended after a chunk".to_string(),
                ))
            }
        }
    }
}

fn read_response(
    stream: &mut TcpStream,
    deadline: &Deadline,
    max_body: usize,
    has_body: bool,
) -> Result<Response, HttpError> {
    let mut r = Reader {
        stream,
        deadline,
        buf: Vec::new(),
        at: 0,
        eof: false,
    };
    let Some(status_line) = r.line(MAX_HEADER_BYTES)? else {
        return Err(HttpError::Cut(
            "the connection ended before a status line".to_string(),
        ));
    };
    let status = parse_status(&status_line)?;
    if status < 200 {
        return Err(HttpError::Protocol(format!(
            "an interim response was sent (status={status})"
        )));
    }
    let mut headers = Vec::new();
    let mut header_bytes = status_line.len();
    loop {
        let Some(line) = r.line(MAX_HEADER_BYTES)? else {
            return Err(HttpError::Cut(
                "the connection ended inside the headers".to_string(),
            ));
        };
        if line.is_empty() {
            break;
        }
        header_bytes += line.len() + 2;
        if header_bytes > MAX_HEADER_BYTES {
            return Err(HttpError::TooLarge(format!(
                "the headers are longer than {MAX_HEADER_BYTES} bytes"
            )));
        }
        headers.push(parse_header(&line)?);
    }

    let mut response = Response {
        status,
        headers,
        body: Vec::new(),
    };
    if let Some(enc) = response.header("content-encoding") {
        if !enc.eq_ignore_ascii_case("identity") {
            return Err(HttpError::Protocol(format!(
                "the body has a content-encoding this client does not read ({enc:?})"
            )));
        }
    }
    let transfer: Vec<&str> = response
        .headers
        .iter()
        .filter(|(n, _)| n == "transfer-encoding")
        .map(|(_, v)| v.as_str())
        .collect();
    let lengths: Vec<&str> = response
        .headers
        .iter()
        .filter(|(n, _)| n == "content-length")
        .map(|(_, v)| v.as_str())
        .collect();
    if !transfer.is_empty() && !lengths.is_empty() {
        return Err(HttpError::Protocol(
            "both transfer-encoding and content-length are present".to_string(),
        ));
    }
    if !has_body || status == 204 || status == 304 {
        return Ok(response);
    }
    if !transfer.is_empty() {
        if transfer.len() != 1 || !transfer[0].eq_ignore_ascii_case("chunked") {
            return Err(HttpError::Protocol(format!(
                "a transfer-encoding other than chunked ({transfer:?})"
            )));
        }
        response.body = chunked_body(&mut r, max_body)?;
        return Ok(response);
    }
    if let Some(first) = lengths.first() {
        if lengths.iter().any(|l| l != first) {
            return Err(HttpError::Protocol(
                "content-length is given twice with different values".to_string(),
            ));
        }
        if first.is_empty() || !first.bytes().all(|b| b.is_ascii_digit()) {
            return Err(HttpError::Protocol(format!(
                "content-length is not a number ({first:?})"
            )));
        }
        let n: usize = first
            .parse()
            .map_err(|_| HttpError::TooLarge(format!("content-length does not fit ({first:?})")))?;
        if n > max_body {
            return Err(HttpError::TooLarge(format!(
                "content-length {n} is over the bound {max_body}"
            )));
        }
        let mut body = Vec::with_capacity(n.min(1 << 20));
        r.take(n, &mut body, "the body")?;
        response.body = body;
        return Ok(response);
    }
    let mut body = Vec::new();
    r.rest(max_body, &mut body)?;
    response.body = body;
    Ok(response)
}

fn exchange(
    method: &str,
    url: &Url,
    extra: &[(String, String)],
    body: Option<&[u8]>,
    wall: Duration,
    max_body: usize,
) -> Result<Response, HttpError> {
    let deadline = Deadline(Instant::now() + wall);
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
    read_response(&mut stream, &deadline, max_body, true)
}

/// `POST url` with a JSON body.
pub fn post(
    url: &Url,
    extra_headers: &[(String, String)],
    body: &[u8],
    wall: Duration,
    max_body: usize,
) -> Result<Response, HttpError> {
    exchange("POST", url, extra_headers, Some(body), wall, max_body)
}

/// `GET url`.
pub fn get(
    url: &Url,
    extra_headers: &[(String, String)],
    wall: Duration,
    max_body: usize,
) -> Result<Response, HttpError> {
    exchange("GET", url, extra_headers, None, wall, max_body)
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

    #[test]
    fn status_lines_and_headers_are_strict() {
        assert_eq!(parse_status(b"HTTP/1.1 200 OK").unwrap(), 200);
        assert_eq!(parse_status(b"HTTP/1.0 404").unwrap(), 404);
        for bad in [
            &b"HTTP/2 200 OK"[..],
            b"200 OK",
            b"HTTP/1.1 20 OK",
            b"HTTP/1.1 2000 OK",
            b"HTTP/1.1 abc OK",
            b"HTTP/1.1 099 x",
            b"HTTP/1.1 600 x",
        ] {
            assert!(parse_status(bad).is_err(), "{bad:?}");
        }
        assert_eq!(
            parse_header(b"Content-Type:  text/plain ").unwrap(),
            ("content-type".to_string(), "text/plain".to_string())
        );
        for bad in [&b"NoColon"[..], b" folded: x", b"bad name: x", b": x"] {
            assert!(parse_header(bad).is_err(), "{bad:?}");
        }
    }
}
