//! The response reader and the writer of requests, held to their framing,
//! their bounds and their one time budget.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-hosted).
//! The older cases are moved whole from the unit tests of `src/http1.rs`.

use om_hosted::http1::*;
use std::io::{ErrorKind, Read, Write};
use std::time::Duration;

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
/// read, a short one or one with no framing is cut. Another read error is an I/O failure and a
/// time limit that passed is `TimedOut`.
#[test]
fn how_a_wire_ends_is_judged_by_the_framing() {
    let deadline = Deadline::after(Duration::from_secs(5));
    let read =
        |answer: &[u8], kind| read_response(&mut wire(answer, Some(kind)), &deadline, 100, true);
    let whole = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";
    assert_eq!(read(whole, ErrorKind::UnexpectedEof).unwrap().body, b"ok");
    // With no framing but the end, nothing says that this was all.
    let unframed = read(b"HTTP/1.0 200 OK\r\n\r\nok", ErrorKind::UnexpectedEof);
    assert!(matches!(unframed, Err(HttpError::Cut(_))));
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

/// Takes one byte a write, slowly, and remembers nothing else.
struct Slow(usize);

impl Read for Slow {
    fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
        Ok(0)
    }
}

impl Write for Slow {
    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        std::thread::sleep(Duration::from_millis(20));
        self.0 += 1;
        Ok(1)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Wire for Slow {
    fn read_within(&mut self, _: Duration) -> std::io::Result<()> {
        Ok(())
    }
    fn write_within(&mut self, _: Duration) -> std::io::Result<()> {
        Ok(())
    }
}

/// HOS-1: a peer that takes a byte at a time cannot stretch a write.
#[test]
fn a_slow_write_ends_with_the_budget() {
    let mut w = Slow(0);
    let deadline = Deadline::after(Duration::from_millis(100));
    assert_eq!(
        write_all(&mut w, &[0; 100], &deadline),
        Err(HttpError::TimedOut)
    );
    assert!(w.0 < 20, "{} writes", w.0);
}
