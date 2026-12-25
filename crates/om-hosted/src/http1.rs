//! The one HTTP/1.1 response reader of the harness's edges.
//!
//! Provenance: written in this repository. The reader was written for the
//! model edge (`om-harness-model::http`, 2026-12-13, ONE_MIND.md §3.6,
//! against `evidence/intake/harness/PLE_LOOP_CONTRACT.txt`, packet P5-03) and
//! a second, looser one for this crate's client (2026-12-20), which then
//! owed "one reader for both edges". Packet LIB-PORT (2026-12-21) pays that:
//! the model edge's strict reader is moved here unchanged in what it accepts,
//! made to read from any [`Wire`] (a plain socket, or a TLS stream over one),
//! and both edges call it. `om-harness-model` depends on this crate, so here
//! is where both can reach it. `om-ple`'s egress calls it too. No source file
//! is carried.
//!
//! # What it does
//!
//! - One wall budget for an exchange. The deadline is re-applied to the
//!   wire before every read, so a server that sends one byte at a time
//!   cannot stretch it.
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
//! No redirects (a 3xx is returned as a response), no keep-alive or
//! pipelining, no `Content-Encoding` (a response that has one other than
//! `identity` is a protocol refusal), no 1xx interim responses (refused).
//! Connecting, TLS and the request's bytes are the caller's.

use std::fmt;
use std::io::{ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// The most bytes of status line and headers a response may have.
pub const MAX_HEADER_BYTES: usize = 64 * 1024;

/// What the reader reads from and the request is written to: a byte stream
/// whose next read or write can be given a time limit.
pub trait Wire: Read + Write {
    /// The next reads fail after `limit` without a byte.
    fn read_within(&mut self, limit: Duration) -> std::io::Result<()>;
    /// The next writes fail after `limit` without progress.
    fn write_within(&mut self, limit: Duration) -> std::io::Result<()>;
}

impl Wire for TcpStream {
    fn read_within(&mut self, limit: Duration) -> std::io::Result<()> {
        self.set_read_timeout(Some(limit))
    }

    fn write_within(&mut self, limit: Duration) -> std::io::Result<()> {
        self.set_write_timeout(Some(limit))
    }
}

#[cfg(feature = "tls")]
impl Wire for rustls::StreamOwned<rustls::ClientConnection, TcpStream> {
    fn read_within(&mut self, limit: Duration) -> std::io::Result<()> {
        self.sock.set_read_timeout(Some(limit))
    }

    fn write_within(&mut self, limit: Duration) -> std::io::Result<()> {
        self.sock.set_write_timeout(Some(limit))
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
pub struct Deadline(Instant);

impl Deadline {
    /// A deadline `wall` from now.
    pub fn after(wall: Duration) -> Deadline {
        Deadline(Instant::now() + wall)
    }

    /// The time left, at least a millisecond; [`HttpError::TimedOut`] when
    /// none is.
    pub fn left(&self) -> Result<Duration, HttpError> {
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

/// Writes a request's bytes within the deadline.
pub fn write_all(
    stream: &mut dyn Wire,
    bytes: &[u8],
    deadline: &Deadline,
) -> Result<(), HttpError> {
    stream
        .write_within(deadline.left()?)
        .map_err(|e| io_error(e, "set write timeout"))?;
    stream
        .write_all(bytes)
        .and_then(|()| stream.flush())
        .map_err(|e| io_error(e, "write the request"))
}

/// A buffered reader that re-applies the deadline before every socket read.
struct Reader<'a> {
    stream: &'a mut dyn Wire,
    deadline: &'a Deadline,
    buf: Vec<u8>,
    at: usize,
    eof: bool,
    /// When the last bytes came.
    last: Option<Instant>,
}

/// When a response came (packet TAP). Filled as it is read, so after a
/// failure it says how far the response got.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Arrivals {
    /// When the status line and the headers were whole.
    pub headers: Option<Instant>,
    /// The body's length after each read that added to it, and when those
    /// bytes came. Both rise.
    pub body: Vec<(usize, Instant)>,
}

impl Arrivals {
    /// When the first `len` bytes of the body were there.
    pub fn at(&self, len: usize) -> Option<Instant> {
        let k = self.body.partition_point(|(have, _)| *have < len);
        self.body.get(k).map(|(_, at)| *at)
    }

    fn grew(&mut self, len: usize, at: Option<Instant>) {
        let Some(at) = at else { return };
        match self.body.last_mut() {
            // More of what one read brought: one entry says it.
            Some((have, then)) if *then == at => *have = len,
            _ => self.body.push((len, at)),
        }
    }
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
            .read_within(self.deadline.left()?)
            .map_err(|e| io_error(e, "set read timeout"))?;
        let mut chunk = [0u8; 8192];
        match self.stream.read(&mut chunk) {
            Ok(0) => {
                self.eof = true;
                Ok(false)
            }
            Ok(n) => {
                self.buf.extend_from_slice(&chunk[..n]);
                self.last = Some(Instant::now());
                Ok(true)
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => Ok(true),
            // A TLS peer that closes without a close_notify: the end of
            // the stream, which the framing then judges (a body its
            // framing says is whole is whole; a short one is cut). A plain
            // socket's read never gives this kind.
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                self.eof = true;
                Ok(false)
            }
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
    fn take(
        &mut self,
        n: usize,
        out: &mut Vec<u8>,
        what: &str,
        when: &mut Arrivals,
    ) -> Result<(), HttpError> {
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
            when.grew(out.len(), self.last);
        }
        Ok(())
    }

    /// Everything until the end of the connection, at most `max` bytes.
    fn rest(
        &mut self,
        max: usize,
        out: &mut Vec<u8>,
        when: &mut Arrivals,
    ) -> Result<(), HttpError> {
        loop {
            if !self.available().is_empty() {
                out.extend_from_slice(self.available());
                when.grew(out.len(), self.last);
            }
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

fn chunked_body(r: &mut Reader<'_>, max: usize, when: &mut Arrivals) -> Result<Vec<u8>, HttpError> {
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
        r.take(size, &mut body, "a chunk", when)?;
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

/// Reads one response within the deadline. `has_body` is false for a
/// request whose answer has none (a `HEAD`).
pub fn read_response(
    stream: &mut dyn Wire,
    deadline: &Deadline,
    max_body: usize,
    has_body: bool,
) -> Result<Response, HttpError> {
    read_response_timed(
        stream,
        deadline,
        max_body,
        has_body,
        &mut Arrivals::default(),
    )
}

/// [`read_response`], and in `when` the moments its parts came (packet TAP).
pub fn read_response_timed(
    stream: &mut dyn Wire,
    deadline: &Deadline,
    max_body: usize,
    has_body: bool,
    when: &mut Arrivals,
) -> Result<Response, HttpError> {
    let mut r = Reader {
        stream,
        deadline,
        buf: Vec::new(),
        at: 0,
        eof: false,
        last: None,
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
    when.headers = r.last;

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
        response.body = chunked_body(&mut r, max_body, when)?;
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
        r.take(n, &mut body, "the body", when)?;
        response.body = body;
        return Ok(response);
    }
    let mut body = Vec::new();
    r.rest(max_body, &mut body, when)?;
    response.body = body;
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wire of fixed bytes that gives one byte per read, so every framing
    /// path is crossed by a read boundary. Its time limits are not kept: no
    /// read of it waits.
    struct ByteWire {
        input: std::io::Cursor<Vec<u8>>,
        written: Vec<u8>,
        /// Ends with this error kind instead of a plain end of stream.
        ends_with: Option<ErrorKind>,
    }
    impl Read for ByteWire {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            let n = b.len().min(1);
            let got = self.input.read(&mut b[..n])?;
            match (got, self.ends_with) {
                (0, Some(kind)) => Err(std::io::Error::new(kind, "the wire's end")),
                _ => Ok(got),
            }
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
    impl Wire for ByteWire {
        fn read_within(&mut self, _limit: Duration) -> std::io::Result<()> {
            Ok(())
        }
        fn write_within(&mut self, _limit: Duration) -> std::io::Result<()> {
            Ok(())
        }
    }
    fn wire(answer: &[u8], ends_with: Option<ErrorKind>) -> ByteWire {
        ByteWire {
            input: std::io::Cursor::new(answer.to_vec()),
            written: Vec::new(),
            ends_with,
        }
    }
    fn run(answer: &[u8], max: usize) -> Result<Response, HttpError> {
        let mut w = wire(answer, None);
        let deadline = Deadline::after(Duration::from_secs(5));
        write_all(&mut w, b"GET / HTTP/1.1\r\n\r\n", &deadline)?;
        assert_eq!(w.written, b"GET / HTTP/1.1\r\n\r\n");
        read_response(&mut w, &deadline, max, true)
    }

    #[test]
    fn the_three_framings_read_the_same_body() {
        let a = run(
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhelloEXTRA",
            100,
        )
        .unwrap();
        let b = run(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhe\r\n3;x=y\r\nllo\r\n0\r\nTrailer: t\r\n\r\n",
            100,
        )
        .unwrap();
        let c = run(b"HTTP/1.0 200 OK\r\n\r\nhello", 100).unwrap();
        for r in [&a, &b, &c] {
            assert_eq!((r.status, r.body.as_slice()), (200, &b"hello"[..]));
        }
        assert_eq!(a.header("content-length"), Some("5"));
        // A body of exactly the bound is read; one byte over is refused.
        assert_eq!(
            run(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello", 5)
                .unwrap()
                .body,
            b"hello"
        );
        assert!(matches!(
            run(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello", 4),
            Err(HttpError::TooLarge(_))
        ));
        assert!(matches!(
            run(b"HTTP/1.0 200 OK\r\n\r\nhello", 4),
            Err(HttpError::TooLarge(_))
        ));
        assert!(matches!(
            run(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n",
                4
            ),
            Err(HttpError::TooLarge(_))
        ));
    }

    #[test]
    fn malformed_answers_are_refused_by_kind() {
        type Is = fn(&HttpError) -> bool;
        let protocol: Is = |e| matches!(e, HttpError::Protocol(_));
        let cut: Is = |e| matches!(e, HttpError::Cut(_));
        let large: Is = |e| matches!(e, HttpError::TooLarge(_));
        for (answer, is, why) in [
            (&b"SMTP 220\r\n\r\n"[..], protocol, "no HTTP version"),
            (b"HTTP/1.1 abc\r\n\r\n", protocol, "not three digits"),
            (b"HTTP/1.1 100 Continue\r\n\r\n", protocol, "interim"),
            (
                b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nshort",
                cut,
                "4 bytes short of the body",
            ),
            (
                b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab",
                protocol,
                "twice with different values",
            ),
            (
                b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n",
                large,
                "over the bound",
            ),
            (
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\n",
                protocol,
                "other than chunked",
            ),
            (
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n",
                protocol,
                "both transfer-encoding and content-length",
            ),
            (
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
                protocol,
                "hex digits",
            ),
            (
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhe",
                cut,
                "after a chunk",
            ),
            (
                b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\n\r\n",
                protocol,
                "content-encoding",
            ),
            (b"HTTP/1.1 200 OK\r\nnocolon\r\n\r\n", protocol, "no colon"),
            (b"HTTP/1.1 200 OK\r\nContent-Le", cut, "inside a line"),
            (b"", cut, "before a status line"),
        ] {
            let e = run(answer, 100).unwrap_err();
            assert!(is(&e) && e.to_string().contains(why), "{e} / {why}");
        }
    }

    /// A stream that ends with `UnexpectedEof` (a TLS peer that sends no
    /// close_notify) is an end of stream: a body whose framing is whole is
    /// read, a short one is cut. Another read error is an I/O failure and a
    /// time limit that passed is `TimedOut`.
    #[test]
    fn how_a_wire_ends_is_judged_by_the_framing() {
        let deadline = Deadline::after(Duration::from_secs(5));
        let read = |answer: &[u8], kind| {
            read_response(&mut wire(answer, Some(kind)), &deadline, 100, true)
        };
        let whole = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";
        assert_eq!(read(whole, ErrorKind::UnexpectedEof).unwrap().body, b"ok");
        assert_eq!(
            read(b"HTTP/1.0 200 OK\r\n\r\nok", ErrorKind::UnexpectedEof)
                .unwrap()
                .body,
            b"ok"
        );
        assert!(matches!(
            read(
                b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nok",
                ErrorKind::UnexpectedEof
            ),
            Err(HttpError::Cut(_))
        ));
        assert!(matches!(
            read(b"HTTP/1.0 200 OK\r\n\r\nok", ErrorKind::ConnectionReset),
            Err(HttpError::Io(_))
        ));
        assert_eq!(
            read(b"HTTP/1.0 200 OK\r\n\r\nok", ErrorKind::TimedOut),
            Err(HttpError::TimedOut)
        );
        assert_eq!(
            read(b"HTTP/1.0 200 OK\r\n\r\nok", ErrorKind::WouldBlock),
            Err(HttpError::TimedOut)
        );
        // A deadline already passed refuses before any read.
        let past = Deadline::after(Duration::ZERO);
        assert_eq!(
            read_response(&mut wire(whole, None), &past, 100, true),
            Err(HttpError::TimedOut)
        );
        // No body is read where the request has none, or the status says so.
        let r = read_response(&mut wire(whole, None), &deadline, 100, false).unwrap();
        assert!(r.body.is_empty());
        let r = read_response(
            &mut wire(b"HTTP/1.1 204 No Content\r\n\r\n", None),
            &deadline,
            100,
            true,
        )
        .unwrap();
        assert_eq!((r.status, r.body.len()), (204, 0));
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
