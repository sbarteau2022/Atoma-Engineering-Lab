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
//!   wire before every read and write, so a peer that sends or takes one
//!   byte at a time cannot stretch it.
//! - The status line and the headers are parsed strictly: a bad status line, a
//!   header with no colon, a folded header, a repeated `Content-Length` with
//!   two values, or `Transfer-Encoding` beside `Content-Length` is a
//!   [`HttpError::Protocol`].
//! - The body is framed by `Transfer-Encoding: chunked` (chunk sizes in hex,
//!   extensions ignored, trailers read and dropped), by `Content-Length`, or,
//!   with neither, by the end of the connection. A body that ends before its
//!   framing says it should is [`HttpError::Cut`], never a short success.
//! - A header or trailer section over 64 KiB, or a body over the caller's
//!   bound, is [`HttpError::TooLarge`].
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
        or_ended(self.set_read_timeout(Some(limit)))
    }

    fn write_within(&mut self, limit: Duration) -> std::io::Result<()> {
        or_ended(self.set_write_timeout(Some(limit)))
    }
}

/// macOS refuses a time limit (EINVAL) on a connection that has ended both
/// ways: a server replied and hung up on a request still coming. No call on
/// it waits, so it needs none. std's refusal of a zero limit has no code.
fn or_ended(set: std::io::Result<()>) -> std::io::Result<()> {
    match set {
        Err(e) if e.raw_os_error() == Some(22) => Ok(()),
        other => other,
    }
}

/// The socket under a TLS stream. rustls makes several socket calls inside
/// one read or write of its own, so the limit is kept here as a moment and
/// each call is given what is left of it.
pub struct Timed {
    sock: TcpStream,
    until: Instant,
}

impl Timed {
    pub fn new(sock: TcpStream, deadline: &Deadline) -> Timed {
        let until = deadline.0;
        Timed { sock, until }
    }

    fn left(&self) -> std::io::Result<Duration> {
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(ErrorKind::TimedOut.into());
        }
        Ok(left)
    }
}

impl Read for Timed {
    fn read(&mut self, into: &mut [u8]) -> std::io::Result<usize> {
        self.sock.read_within(self.left()?)?;
        self.sock.read(into)
    }
}

impl Write for Timed {
    fn write(&mut self, from: &[u8]) -> std::io::Result<usize> {
        self.sock.write_within(self.left()?)?;
        self.sock.write(from)
    }

    // A socket holds nothing back.
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Wire for Timed {
    fn read_within(&mut self, limit: Duration) -> std::io::Result<()> {
        self.until = Instant::now() + limit;
        Ok(())
    }

    fn write_within(&mut self, limit: Duration) -> std::io::Result<()> {
        self.read_within(limit)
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
    mut bytes: &[u8],
    deadline: &Deadline,
) -> Result<(), HttpError> {
    let doing = "write the request";
    // Not `Write::write_all`: its limit would start again with each part.
    loop {
        stream
            .write_within(deadline.left()?)
            .map_err(|e| io_error(e, "set write timeout"))?;
        if bytes.is_empty() {
            return stream.flush().map_err(|e| io_error(e, doing));
        }
        match stream.write(bytes) {
            Ok(0) => {
                return Err(HttpError::Io(format!("{doing}: no byte was taken")));
            }
            Ok(n) => bytes = &bytes[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(io_error(e, doing)),
        }
    }
}

/// A buffered reader that re-applies the deadline before every socket read.
struct Reader<'a> {
    stream: &'a mut dyn Wire,
    deadline: &'a Deadline,
    buf: Vec<u8>,
    at: usize,
    eof: bool,
    /// The end came without the TLS peer saying so.
    unsaid: bool,
    /// When the last bytes came.
    last: Option<Instant>,
}

/// When a response came (packet TAP). Filled as it is read, so after a
/// failure it says how far the response got.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Arrivals {
    /// When the status line and the headers were whole.
    pub headers: Option<Instant>,
    /// The status they gave: what was said even when the body then fails.
    pub status: Option<u16>,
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

impl<'a> Reader<'a> {
    fn new(stream: &'a mut dyn Wire, deadline: &'a Deadline) -> Reader<'a> {
        Reader {
            stream,
            deadline,
            buf: Vec::new(),
            at: 0,
            eof: false,
            unsaid: false,
            last: None,
        }
    }

    fn fill(&mut self) -> Result<bool, HttpError> {
        if self.eof {
            return Ok(false);
        }
        // What was used goes, so the buffer stays near one read and a line.
        self.buf.drain(..self.at);
        self.at = 0;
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
            // A TLS peer that closes without a close_notify: the end of the
            // stream. A body whose framing says it is whole is whole; one
            // that only the end frames may have been cut by anybody on the
            // way (RFC 9112 9.8). A plain socket's read never gives this kind.
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                self.eof = true;
                self.unsaid = true;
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
        // How far no terminator starts, so no byte is searched twice.
        let mut searched = 0;
        loop {
            let have = self.available();
            let end = have[searched..].windows(2).position(|w| w == b"\r\n");
            // The line's length, or the least it can still come to: a last
            // `\r` may be the terminator's.
            let len = match end {
                Some(pos) => searched + pos,
                None => have.len() - usize::from(have.ends_with(b"\r")),
            };
            if len > max {
                return Err(HttpError::TooLarge(format!(
                    "a line is longer than {max} bytes"
                )));
            }
            if end.is_some() {
                let line = have[..len].to_vec();
                self.at += len + 2;
                return Ok(Some(line));
            }
            searched = have.len().saturating_sub(1);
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
                if self.unsaid {
                    return Err(HttpError::Cut(
                        "the TLS connection ended without a close, and only its end frames the body"
                            .to_string(),
                    ));
                }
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
    // RFC 9110 5.5 and RFC 9112 2.2; only space and tab are its whitespace.
    if value.contains(['\r', '\n', '\0']) {
        return Err(proto(format!(
            "a header value holds a bare CR, LF or NUL ({text:?})"
        )));
    }
    Ok((
        name.to_ascii_lowercase(),
        value.trim_matches([' ', '\t']).to_string(),
    ))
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
        let size_text = text.split(';').next().unwrap_or("");
        let size_text = size_text.trim_matches([' ', '\t']);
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
            // Trailers: header lines until an empty one, bounded as a whole.
            let mut trailer_bytes = 0;
            loop {
                match r.line(MAX_HEADER_BYTES)? {
                    Some(l) if l.is_empty() => return Ok(body),
                    Some(l) => {
                        trailer_bytes += l.len() + 2;
                        if trailer_bytes > MAX_HEADER_BYTES {
                            return Err(HttpError::TooLarge(format!(
                                "the trailers are longer than {MAX_HEADER_BYTES} bytes"
                            )));
                        }
                    }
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
    let mut r = Reader::new(stream, deadline);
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
    when.status = Some(status);

    let mut response = Response {
        status,
        headers,
        body: Vec::new(),
    };
    for (name, enc) in &response.headers {
        if name == "content-encoding" && !enc.eq_ignore_ascii_case("identity") {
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

    fn run(answer: &[u8], max: usize) -> Result<Response, HttpError> {
        let mut w = Pieces(std::io::Cursor::new(answer.to_vec()), 1);
        read_response(&mut w, &Deadline::after(Duration::from_secs(5)), max, true)
    }

    #[test]
    fn only_an_ended_connection_goes_without_a_limit() {
        let set = |code| or_ended(Err(std::io::Error::from_raw_os_error(code)));
        assert!(or_ended(Ok(())).is_ok() && set(22).is_ok() && set(9).is_err());
        assert!(or_ended(Err(ErrorKind::InvalidInput.into())).is_err());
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

    /// HOS-2: what was read and used is not kept, and trailers have the
    /// headers' bound in total.
    #[test]
    fn consumed_bytes_are_dropped_and_trailers_are_bounded() {
        let mut input = "1\r\nx\r\n".repeat(50_000).into_bytes();
        input.extend_from_slice(b"0\r\n\r\n");
        let mut w = Pieces(std::io::Cursor::new(input), usize::MAX);
        let deadline = Deadline::after(Duration::from_secs(20));
        let mut r = Reader::new(&mut w, &deadline);
        let body = chunked_body(&mut r, 1 << 20, &mut Arrivals::default()).unwrap();
        assert_eq!(body.len(), 50_000);
        assert!(r.buf.len() <= 16 * 1024, "{} bytes kept", r.buf.len());

        let mut answer = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n".to_vec();
        answer.extend_from_slice("t: 1\r\n".repeat(MAX_HEADER_BYTES / 6 + 1).as_bytes());
        answer.extend_from_slice(b"\r\n");
        assert!(matches!(run(&answer, 100), Err(HttpError::TooLarge(_))));
    }

    /// Gives at most `piece` bytes a read.
    struct Pieces(std::io::Cursor<Vec<u8>>, usize);

    impl Read for Pieces {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            let n = b.len().min(self.1);
            self.0.read(&mut b[..n])
        }
    }

    impl Write for Pieces {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Wire for Pieces {
        fn read_within(&mut self, _: Duration) -> std::io::Result<()> {
            Ok(())
        }
        fn write_within(&mut self, _: Duration) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// HOS-3: a line's bound holds whether its end had come or not, and a
    /// line of exactly the bound is read however it is cut.
    #[test]
    fn a_line_s_bound_does_not_depend_on_the_pieces() {
        let line = |len: usize, piece: usize| {
            let mut bytes = vec![b'a'; len];
            bytes.extend_from_slice(b"\r\n");
            let mut w = Pieces(std::io::Cursor::new(bytes), piece);
            let deadline = Deadline::after(Duration::from_secs(5));
            let got = Reader::new(&mut w, &deadline).line(8);
            got.map(|l| l.map(|l| l.len()))
        };
        for piece in [1, 2, 9, 4096] {
            assert_eq!(line(8, piece), Ok(Some(8)), "piece={piece}");
            assert!(
                matches!(line(9, piece), Err(HttpError::TooLarge(_))),
                "piece={piece}"
            );
        }
    }

    /// HOS-3: a bare CR, LF or NUL is in no header value, only space and tab
    /// are trimmed, and every `Content-Encoding` is looked at.
    #[test]
    fn header_values_and_chunk_sizes_are_strict() {
        for bad in [&b"a: x\ry"[..], b"a: x\ny", b"a: x\0y", b"a: x\n"] {
            assert!(parse_header(bad).is_err(), "{bad:?}");
        }
        assert_eq!(parse_header(b"a: \tx \t").unwrap().1, "x");
        assert_eq!(parse_header(b"a: x\x0c").unwrap().1, "x\x0c");
        for answer in [
            &b"HTTP/1.1 200 OK\r\nContent-Length: 1\x0b\r\n\r\nx"[..],
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1\n\r\nx\r\n0\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nContent-Encoding: identity\r\nContent-Encoding: gzip\r\n\r\n",
        ] {
            assert!(
                matches!(run(answer, 100), Err(HttpError::Protocol(_))),
                "{answer:?}"
            );
        }
    }
}
