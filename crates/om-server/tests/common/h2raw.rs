//! An HTTP/2 client that writes its frames by hand, so that a test can send
//! what no honest client library would (packet XPORT-1).
//!
//! Provenance: written in this repository (2026-12-24, packet XPORT-1) from
//! RFC 9113 (§3.4, §4.1, §6) and RFC 7541 (§5.1, §5.2, §6.2.2). It knows no
//! more of HPACK than a literal field on the way out and an indexed `:status`
//! on the way in.

use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub const DATA: u8 = 0;
pub const HEADERS: u8 = 1;
pub const RST_STREAM: u8 = 3;
pub const SETTINGS: u8 = 4;
pub const GOAWAY: u8 = 7;
pub const WINDOW_UPDATE: u8 = 8;
pub const CONTINUATION: u8 = 9;

pub const END_STREAM: u8 = 1;
pub const ACK: u8 = 1;
pub const END_HEADERS: u8 = 4;

pub struct Frame {
    pub kind: u8,
    pub flags: u8,
    pub stream: u32,
    pub payload: Vec<u8>,
}

/// A connection. A thread reads it the whole time, so that the peer can always
/// write: a test that fills the socket's buffers would measure those.
pub struct H2 {
    sock: TcpStream,
    frames: mpsc::Receiver<Frame>,
    next: u32,
    settings: Vec<(u16, u32)>,
}

impl H2 {
    /// Connects and writes the preface and an empty SETTINGS frame.
    pub fn open(addr: SocketAddr) -> H2 {
        let mut sock = TcpStream::connect(addr).unwrap();
        sock.set_nodelay(true).unwrap();
        sock.write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n").unwrap();
        let (tx, frames) = mpsc::channel();
        let mut from = sock.try_clone().unwrap();
        std::thread::spawn(move || {
            let mut head = [0u8; 9];
            while from.read_exact(&mut head).is_ok() {
                let len = u32::from_be_bytes([0, head[0], head[1], head[2]]) as usize;
                let mut payload = vec![0; len];
                if from.read_exact(&mut payload).is_err() {
                    return;
                }
                let stream = u32::from_be_bytes([head[5], head[6], head[7], head[8]]) & !(1 << 31);
                let frame = Frame {
                    kind: head[3],
                    flags: head[4],
                    stream,
                    payload,
                };
                if tx.send(frame).is_err() {
                    return;
                }
            }
        });
        let mut h2 = H2 {
            sock,
            frames,
            next: 1,
            settings: Vec::new(),
        };
        h2.frame(SETTINGS, 0, 0, &[]).unwrap();
        h2
    }

    pub fn frame(
        &mut self,
        kind: u8,
        flags: u8,
        stream: u32,
        payload: &[u8],
    ) -> std::io::Result<()> {
        let len = u32::try_from(payload.len()).unwrap().to_be_bytes();
        let mut out = vec![len[1], len[2], len[3], kind, flags];
        out.extend(stream.to_be_bytes());
        out.extend(payload);
        self.sock.write_all(&out)
    }

    /// A stream number of the client's not used before.
    pub fn stream(&mut self) -> u32 {
        self.next += 2;
        self.next - 2
    }

    /// The next frame, or `None` when none came by `until` or the peer closed.
    pub fn read(&mut self, until: Instant) -> Option<Frame> {
        let left = until.saturating_duration_since(Instant::now());
        self.frames.recv_timeout(left).ok()
    }

    /// The server's own SETTINGS, which it sends once it has taken the
    /// connection; acknowledged.
    pub fn settled(&mut self, wait: Duration) -> bool {
        let until = Instant::now() + wait;
        while let Some(f) = self.read(until) {
            if f.kind == SETTINGS && f.flags & ACK == 0 {
                for s in f.payload.as_chunks::<6>().0 {
                    let value = u32::from_be_bytes([s[2], s[3], s[4], s[5]]);
                    self.settings
                        .push((u16::from_be_bytes([s[0], s[1]]), value));
                }
                self.frame(SETTINGS, ACK, 0, &[]).unwrap();
                return true;
            }
        }
        false
    }

    /// What the server's SETTINGS said of `id`.
    pub fn setting(&self, id: u16) -> Option<u32> {
        self.settings.iter().find(|s| s.0 == id).map(|s| s.1)
    }

    /// Whether the peer has ended the connection: a GOAWAY frame that names an
    /// error, or the socket closed. Reads everything that has arrived.
    pub fn ended(&mut self) -> bool {
        loop {
            match self.frames.try_recv() {
                Ok(f) if f.kind == GOAWAY && f.payload[4..8] != [0; 4] => return true,
                Ok(_) => {}
                Err(mpsc::TryRecvError::Empty) => return false,
                Err(mpsc::TryRecvError::Disconnected) => return true,
            }
        }
    }

    /// `GET path`, answered with status 200 by `wait`.
    pub fn answers(&mut self, path: &str, wait: Duration) -> bool {
        let id = self.stream();
        let head = block("GET", path, &[]);
        if self
            .frame(HEADERS, END_STREAM | END_HEADERS, id, &head)
            .is_err()
        {
            return false;
        }
        let until = Instant::now() + wait;
        while let Some(f) = self.read(until) {
            if f.kind == HEADERS && f.stream == id {
                return is_200(&f.payload);
            }
        }
        false
    }
}

impl Drop for H2 {
    fn drop(&mut self) {
        // The reading thread holds the other handle.
        if let Err(e) = self.sock.shutdown(Shutdown::Both) {
            assert_eq!(e.kind(), ErrorKind::NotConnected, "{e}");
        }
    }
}

/// `:status: 200` is entry 8 of the static table; a size update may stand
/// before it.
pub fn is_200(block: &[u8]) -> bool {
    block.iter().find(|b| *b & 0xe0 != 0x20) == Some(&0x88)
}

/// A header block of literal fields, no indexing and no Huffman code.
pub fn block(method: &str, path: &str, extra: &[(&str, &str)]) -> Vec<u8> {
    let mut out = Vec::new();
    let pseudo = [
        (":method", method),
        (":scheme", "http"),
        (":path", path),
        (":authority", "localhost"),
    ];
    for (name, value) in pseudo.iter().chain(extra) {
        out.push(0);
        string(&mut out, name);
        string(&mut out, value);
    }
    out
}

/// A string literal: its length on a 7-bit prefix, then its bytes.
fn string(out: &mut Vec<u8>, s: &str) {
    let mut n = s.len();
    if n < 127 {
        out.push(n as u8);
    } else {
        out.push(127);
        n -= 127;
        while n >= 128 {
            out.push((n % 128) as u8 | 128);
            n /= 128;
        }
        out.push(n as u8);
    }
    out.extend(s.as_bytes());
}
