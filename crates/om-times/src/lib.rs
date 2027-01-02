//! The times log: when things happened in a run, beside the record of what
//! happened.
//!
//! Provenance: written in this repository (2026-12-25, packet TAP, ONE_MIND.md
//! §8.4.64). The chained frame is [`chain`]'s. No source file is carried.
//!
//! # Why its own file
//!
//! A run record replays bit for bit, and a clock reading never does. So a
//! reading that no decision used is kept out of the record: it goes into
//! `times.log` beside it. The record is the same with this file, without it,
//! or after it was lost.
//!
//! Two programs write one, each about what only it can see:
//!
//! | Side | Where | Frames |
//! |---|---|---|
//! | server (`om-drive`) | the run directory | a request admitted, a step concluded (with the engine's own four stamps and what each request got), a request ended |
//! | harness (`om-harness-model`) | the run folder | one model call: sent, answered, every piece of the reply, over |
//!
//! # The clock
//!
//! `at` is nanoseconds since the log was opened, on the process's monotonic
//! clock, read by the thread that writes the frame; it never goes down in a
//! log. The header has the wall clock at the opening, in milliseconds since
//! 1970, which only says what day it was. Readings of two logs are never
//! subtracted from each other.
//!
//! # Encoding
//!
//! Integers are little endian; a tag of 0 is never written.
//!
//! ```text
//! log    = header frame*            (the frame is [`chain`]'s)
//! header = "om-times-log" (12 bytes) version:u16 (2; 1 is read) side:u8 (1 server, 2 harness)
//!          beside:32 unix_ms:u64
//! domain = "om-times-frame-v1"
//! kinds  = 1 admitted  ticket:u64
//!          2 step      plan:u64 status:i32 engine n:u32 ( ticket:u64 tokens:u32 )*
//!          3 ended     ticket:u64
//!          4 call      n:u32 request:32 sent:u64 answered:opt how:u8 cached:opt thinking:opt
//!                      m:u32 piece:u64*
//!          5 closed
//!          6 stages    plan:u64 planned:u64 submit:u64 wait:u64 record:u64 apply:u64
//!                      journal:u64
//!          7 memory    active:opt cache:opt peak:opt pages_used:u32 pages:u32
//!                      states_used:u32 states:u32
//! engine = 0x01 | 0x02 submit:u64 start:u64 exec_end:u64 done:u64
//! opt    = 0x01 | 0x02 u64
//! ```
//!
//! Kinds 6 and 7 are version 2's (packet STEP-LEDGER, 2026-12-28,
//! `evidence/times/step-ledger/PREREG.txt`): the server's own stages around a
//! step's engine call, as durations in nanoseconds, and what the engine and
//! the pools hold after it. A version 1 log holds neither and still reads.
//!
//! `beside` is a digest of what the log stands beside: the identity the
//! server's record stands for, or the plan of the harness's run.
//!
//! # Stated limits
//!
//! - **No key.** The chain shows an edit only against a head kept elsewhere
//!   (`om-seal` binds it).
//! - **Written, not synced, frame by frame.** The bytes are in the operating
//!   system's hands when [`Writer::append`] returns, so a killed process
//!   loses at most the frame it was writing; a machine that loses power can
//!   lose more. [`Writer::close`] syncs.
//! - **A cut is not told from some damage.** A changed length in the middle
//!   of a whole log can make what follows look like one frame cut short. A
//!   caller that knows the run ended must require [`Times::closed`], no
//!   [`Times::torn`] bytes, and [`Times::head`] as it was kept elsewhere.
//! - **At most [`chain::LARGEST_LOG`] bytes** are written, and read.
//! - **No text.** No prompt, reply, argument, path or key is in a frame: a
//!   request is its digest.

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

pub mod chain;

use chain::{Appender, Cut, Form};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::path::Path;
use std::time::Instant;

/// The file's name in a run directory and in a run folder.
pub const FILE_TIMES: &str = "times.log";
const MAGIC: &[u8; 12] = b"om-times-log";
const VERSION: u16 = 2;
/// The oldest version read: it holds no frame of kind 6 or 7.
const VERSION_FIRST: u16 = 1;
const HEADER_LEN: usize = 12 + 2 + 1 + 32 + 8;
/// The most pieces of one reply, and the most requests of one step, a frame
/// holds.
pub const MAX_ITEMS: usize = 1 << 20;
const FORM: Form = Form {
    name: "times",
    domain: b"om-times-frame-v1",
    lost: "the run is no longer timed",
    max_body: 49 + 128 + MAX_ITEMS * 12,
};

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    FORM.refuse(what, detail)
}

/// Who wrote a log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// `om-drive`: admitted, step and ended frames.
    Server,
    /// `om-harness-model`: call frames.
    Harness,
}

/// The engine's own stamps of one step: nanoseconds on the engine's clock,
/// whose zero is its creation and not this log's opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineStamps {
    pub submit: u64,
    pub start: u64,
    pub exec_end: u64,
    pub done: u64,
}

/// What came of asking for a reply piece by piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// The reply was a stream: `pieces` has a reading for each.
    Streamed,
    /// A stream was asked for and a whole reply came.
    AnsweredWhole,
    /// The operator said not to ask for a stream.
    NotAsked,
    /// No whole answer came, or an answer that is no reply (an error status).
    NoReply,
}

const HOWS: [How; 4] = [
    How::Streamed,
    How::AnsweredWhole,
    How::NotAsked,
    How::NoReply,
];

/// One model call as the harness saw it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    /// 1, 2, ...: the port's calls in order, retries included, which is the
    /// order of the loop log's model attempts.
    pub n: u32,
    /// SHA-256 of the request's bytes; zero when none could be written.
    pub request: Digest32,
    /// Before the connection was opened.
    pub sent: u64,
    /// When the answer's headers were whole.
    pub answered: Option<u64>,
    pub how: How,
    /// Prompt tokens the endpoint says it read from its cache; `None` when it
    /// says nothing about it.
    pub cached: Option<u64>,
    /// Completion tokens the endpoint says went to reasoning.
    pub thinking: Option<u64>,
    /// When each piece that carried content was whole, in order. A piece is
    /// one server-sent event; how many tokens are in it is the endpoint's
    /// choice.
    pub pieces: Vec<u64>,
}

/// Packet STEP-LEDGER. The server's own time around one step's engine call,
/// each a duration in nanoseconds on the process's monotonic clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stages {
    /// The scheduler input that made the plan.
    pub planned: u64,
    /// Mapping the plan and handing it to the engine.
    pub submit: u64,
    /// Blocked until the engine's result is in hand.
    pub wait: u64,
    /// The forward records, the state digests and the record's entries.
    pub record: u64,
    /// The scheduler taking the result.
    pub apply: u64,
    /// The journal's checkpoint after the step; 0 when none was due.
    pub journal: u64,
}

impl Stages {
    /// The six, in the order they are written.
    pub fn each(&self) -> [u64; 6] {
        [
            self.planned,
            self.submit,
            self.wait,
            self.record,
            self.apply,
            self.journal,
        ]
    }
}

/// Packet STEP-LEDGER. What the engine and the pools hold after a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    /// The engine's bytes in use, kept for reuse, and the most ever in use.
    /// `None`: the executor did not say.
    pub active: Option<u64>,
    pub cache: Option<u64>,
    pub peak: Option<u64>,
    /// Pages in use and in all; saved states in use and in all.
    pub pages_used: u32,
    pub pages: u32,
    pub states_used: u32,
    pub states: u32,
}

/// What one frame says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum What {
    /// The server admitted a request.
    Admitted {
        ticket: u64,
    },
    Step {
        plan: u64,
        /// 0 when the engine ran the step.
        status: i32,
        /// `None` when the engine refused the plan: it has no stamps then.
        engine: Option<EngineStamps>,
        /// Each request that got tokens in this step, and how many.
        tokens: Vec<(u64, u32)>,
    },
    /// A request ended.
    Ended {
        ticket: u64,
    },
    Call(Call),
    /// The last frame of a log that was closed.
    Closed,
    /// The server's stages around the step of `plan`.
    Stages {
        plan: u64,
        stages: Stages,
    },
    /// What is held after a step.
    Memory(Held),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// 1, 2, ... in the log.
    pub seq: u64,
    /// Nanoseconds since the log was opened.
    pub at: u64,
    pub what: What,
    /// What the next frame names as its `prev`.
    pub digest: Digest32,
}

fn put_opt(out: &mut Vec<u8>, v: Option<u64>) {
    match v {
        None => out.push(1),
        Some(v) => {
            out.push(2);
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

fn put_len(out: &mut Vec<u8>, n: usize, of: &str) -> Result<(), OmError> {
    if n > MAX_ITEMS {
        return Err(refuse(
            "a frame holds too many items",
            format!("{of}={n}, max={MAX_ITEMS}"),
        ));
    }
    out.extend_from_slice(&(n as u32).to_le_bytes());
    Ok(())
}

fn encode_what(what: &What, out: &mut Vec<u8>) -> Result<(), OmError> {
    match what {
        What::Admitted { ticket } => {
            out.push(1);
            out.extend_from_slice(&ticket.to_le_bytes());
        }
        What::Step {
            plan,
            status,
            engine,
            tokens,
        } => {
            out.push(2);
            out.extend_from_slice(&plan.to_le_bytes());
            out.extend_from_slice(&status.to_le_bytes());
            match engine {
                None => out.push(1),
                Some(e) => {
                    out.push(2);
                    for v in [e.submit, e.start, e.exec_end, e.done] {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            put_len(out, tokens.len(), "requests")?;
            for (ticket, n) in tokens {
                out.extend_from_slice(&ticket.to_le_bytes());
                out.extend_from_slice(&n.to_le_bytes());
            }
        }
        What::Ended { ticket } => {
            out.push(3);
            out.extend_from_slice(&ticket.to_le_bytes());
        }
        What::Call(c) => {
            out.push(4);
            out.extend_from_slice(&c.n.to_le_bytes());
            out.extend_from_slice(&c.request.0);
            out.extend_from_slice(&c.sent.to_le_bytes());
            put_opt(out, c.answered);
            let how = HOWS.iter().position(|h| *h == c.how).unwrap_or(0);
            out.push(how as u8 + 1);
            put_opt(out, c.cached);
            put_opt(out, c.thinking);
            put_len(out, c.pieces.len(), "pieces")?;
            for p in &c.pieces {
                out.extend_from_slice(&p.to_le_bytes());
            }
        }
        What::Closed => out.push(5),
        What::Stages { plan, stages } => {
            out.push(6);
            out.extend_from_slice(&plan.to_le_bytes());
            for v in stages.each() {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        What::Memory(h) => {
            out.push(7);
            for v in [h.active, h.cache, h.peak] {
                put_opt(out, v);
            }
            for v in [h.pages_used, h.pages, h.states_used, h.states] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    Ok(())
}

/// A times log being written.
pub struct Writer(Appender);

impl Writer {
    /// Makes `times.log` in `dir`, which must not hold one. The file is this
    /// account's own.
    pub fn create(dir: &Path, side: Side, beside: Digest32) -> Result<Writer, OmError> {
        Writer::create_as(dir, side, beside, VERSION)
    }

    fn create_as(
        dir: &Path,
        side: Side,
        beside: Digest32,
        version: u16,
    ) -> Result<Writer, OmError> {
        let path = dir.join(FILE_TIMES);
        let unix_ms = chain::unix_ms(FORM, &path)?;
        let mut header = Vec::with_capacity(HEADER_LEN);
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&version.to_le_bytes());
        header.push(match side {
            Side::Server => 1,
            Side::Harness => 2,
        });
        header.extend_from_slice(&beside.0);
        header.extend_from_slice(&unix_ms.to_le_bytes());
        Appender::create(FORM, path, &header).map(Writer)
    }

    /// The reading `at` would have now.
    pub fn now(&self) -> u64 {
        self.reading(Instant::now())
    }

    /// The reading of a moment; one before the log was opened reads 0.
    pub fn reading(&self, at: Instant) -> u64 {
        self.0.reading(at)
    }

    /// Whether the log still takes frames: the failure that ended it, if one
    /// did. A caller asks before it does the next thing worth recording.
    pub fn check(&self) -> Result<(), OmError> {
        self.0.check()
    }

    /// Appends one frame, read now. The first failure ends the log: this
    /// call and every later one return it.
    pub fn append(&mut self, what: &What) -> Result<Digest32, OmError> {
        self.0.append(|body| encode_what(what, body))
    }

    /// Appends the closing frame and syncs the file. Returns the head.
    pub fn close(&mut self) -> Result<Digest32, OmError> {
        self.0.close(|body| encode_what(&What::Closed, body))
    }
}

/// A times log as read back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Times {
    pub side: Side,
    pub beside: Digest32,
    /// The wall clock when the log was opened, milliseconds since 1970.
    pub unix_ms: u64,
    pub frames: Vec<Frame>,
    /// The last whole frame's digest; the header's when there is none.
    pub head: Digest32,
    /// Whether the last frame closes the log.
    pub closed: bool,
    /// Bytes of a last frame cut short, dropped (0 when none).
    pub torn: usize,
}

impl Times {
    /// Every call of a harness's log, in order.
    pub fn calls(&self) -> impl Iterator<Item = (&Frame, &Call)> {
        self.frames.iter().filter_map(|f| match &f.what {
            What::Call(c) => Some((f, c)),
            _ => None,
        })
    }
}

fn opt(c: &mut Cut<'_>) -> Result<Option<u64>, OmError> {
    match c.u8()? {
        1 => Ok(None),
        2 => c.u64().map(Some),
        _ => Err(c.bad("an unknown tag of an optional reading")),
    }
}

fn count(c: &mut Cut<'_>, each: usize) -> Result<usize, OmError> {
    let n = c.u32()? as usize;
    // Held to what is there before anything is allocated.
    if n > MAX_ITEMS || n * each > c.left() {
        return Err(c.bad("a count says more items than the frame has"));
    }
    Ok(n)
}

fn what(c: &mut Cut<'_>, version: u16) -> Result<What, OmError> {
    Ok(match c.u8()? {
        1 => What::Admitted { ticket: c.u64()? },
        2 => {
            let plan = c.u64()?;
            let status = c.u32()? as i32;
            let engine = match c.u8()? {
                1 => None,
                2 => Some(EngineStamps {
                    submit: c.u64()?,
                    start: c.u64()?,
                    exec_end: c.u64()?,
                    done: c.u64()?,
                }),
                _ => return Err(c.bad("an unknown tag of the engine's stamps")),
            };
            let n = count(c, 12)?;
            let mut tokens = Vec::with_capacity(n);
            for _ in 0..n {
                tokens.push((c.u64()?, c.u32()?));
            }
            What::Step {
                plan,
                status,
                engine,
                tokens,
            }
        }
        3 => What::Ended { ticket: c.u64()? },
        4 => {
            let n = c.u32()?;
            let request = c.digest()?;
            let sent = c.u64()?;
            let answered = opt(c)?;
            let how = usize::from(c.u8()?)
                .checked_sub(1)
                .and_then(|k| HOWS.get(k))
                .copied()
                .ok_or_else(|| c.bad("an unknown way a reply came"))?;
            let cached = opt(c)?;
            let thinking = opt(c)?;
            let m = count(c, 8)?;
            let mut pieces = Vec::with_capacity(m);
            for _ in 0..m {
                pieces.push(c.u64()?);
            }
            What::Call(Call {
                n,
                request,
                sent,
                answered,
                how,
                cached,
                thinking,
                pieces,
            })
        }
        5 => What::Closed,
        6 if version > VERSION_FIRST => What::Stages {
            plan: c.u64()?,
            stages: Stages {
                planned: c.u64()?,
                submit: c.u64()?,
                wait: c.u64()?,
                record: c.u64()?,
                apply: c.u64()?,
                journal: c.u64()?,
            },
        },
        7 if version > VERSION_FIRST => What::Memory(Held {
            active: opt(c)?,
            cache: opt(c)?,
            peak: opt(c)?,
            pages_used: c.u32()?,
            pages: c.u32()?,
            states_used: c.u32()?,
            states: c.u32()?,
        }),
        _ => return Err(c.bad("an unknown kind of frame")),
    })
}

/// Reads a log: its header, its chain, its numbers and its order. A last
/// frame cut short is what a kill leaves: it is dropped and counted. Anything
/// else wrong is refused with the frame's number.
pub fn decode(bytes: &[u8]) -> Result<Times, OmError> {
    if bytes.len() < HEADER_LEN || &bytes[..12] != MAGIC {
        return Err(refuse(
            "the file does not start with a times log's header",
            "offset=0",
        ));
    }
    let mut c = Cut::new(FORM, bytes, 12);
    let version = c.u16()?;
    if !(VERSION_FIRST..=VERSION).contains(&version) {
        return Err(refuse(
            "a version this build does not read",
            format!("version={version}, known={VERSION_FIRST}..={VERSION}"),
        ));
    }
    let side = match c.u8()? {
        1 => Side::Server,
        2 => Side::Harness,
        _ => return Err(c.bad("an unknown side")),
    };
    let beside = c.digest()?;
    let unix_ms = c.u64()?;
    let mut frames: Vec<Frame> = Vec::new();
    let mut calls = 0u32;
    let end = c.frames(|seq, at, digest, b| {
        let what = what(b, version)?;
        match (&what, side) {
            (What::Closed, _) => {}
            (What::Call(call), Side::Harness) => {
                calls += 1;
                if call.n != calls {
                    return Err(b.bad("a call is out of its place"));
                }
                let mut before = call.sent;
                for t in call.answered.iter().chain(&call.pieces).chain([&at]) {
                    if *t < before {
                        return Err(b.bad("a call's readings go back"));
                    }
                    before = *t;
                }
                if !call.pieces.is_empty() && call.how != How::Streamed {
                    return Err(b.bad("a reply that was no stream has pieces"));
                }
            }
            (
                What::Admitted { .. }
                | What::Step { .. }
                | What::Ended { .. }
                | What::Stages { .. }
                | What::Memory(_),
                Side::Server,
            ) => {}
            _ => return Err(b.bad("a frame of the other side's kind")),
        }
        let closes = what == What::Closed;
        frames.push(Frame {
            seq,
            at,
            what,
            digest,
        });
        Ok(closes)
    })?;
    Ok(Times {
        side,
        beside,
        unix_ms,
        frames,
        head: end.head,
        closed: end.closed,
        torn: end.torn,
    })
}

/// Reads `times.log` of a directory; `None` when it has none.
pub fn read(dir: &Path) -> Result<Option<Times>, OmError> {
    chain::read_log(FORM, &dir.join(FILE_TIMES))?
        .map(|bytes| decode(&bytes))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::path::PathBuf;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("om-times-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn call(n: u32, sent: u64, pieces: Vec<u64>) -> What {
        What::Call(Call {
            n,
            request: Digest32([7; 32]),
            sent,
            answered: pieces.first().copied(),
            how: How::Streamed,
            cached: Some(3),
            thinking: None,
            pieces,
        })
    }

    fn server(name: &str) -> (PathBuf, Vec<What>) {
        let d = dir(name);
        let said = vec![
            What::Admitted { ticket: 1 },
            What::Step {
                plan: 1,
                status: 0,
                engine: Some(EngineStamps {
                    submit: 1,
                    start: 2,
                    exec_end: 3,
                    done: 4,
                }),
                tokens: vec![(1, 2)],
            },
            What::Step {
                plan: 2,
                status: -5,
                engine: None,
                tokens: vec![],
            },
            What::Stages {
                plan: 1,
                stages: Stages {
                    planned: 5,
                    submit: 6,
                    wait: 7,
                    record: 8,
                    apply: 9,
                    journal: 10,
                },
            },
            What::Memory(Held {
                active: Some(10),
                cache: None,
                peak: Some(12),
                pages_used: 3,
                pages: 4,
                states_used: 1,
                states: 2,
            }),
            What::Ended { ticket: 1 },
        ];
        let mut w = Writer::create(&d, Side::Server, Digest32([1; 32])).unwrap();
        for s in &said {
            w.append(s).unwrap();
        }
        let head = w.close().unwrap();
        assert_eq!(read(&d).unwrap().unwrap().head, head);
        (d, said)
    }

    #[test]
    fn a_log_reads_back_as_it_was_written() {
        let (d, mut said) = server("back");
        let t = read(&d).unwrap().unwrap();
        said.push(What::Closed);
        let got: Vec<What> = t.frames.iter().map(|f| f.what.clone()).collect();
        assert_eq!(got, said);
        assert!(t.closed && t.torn == 0 && t.side == Side::Server);
        assert!(t.unix_ms > 1_700_000_000_000);
        std::fs::remove_dir_all(d).unwrap();
        assert_eq!(read(Path::new("/nonexistent")).unwrap(), None);
    }

    #[test]
    fn every_changed_byte_is_refused_and_every_cut_is_seen() {
        let (d, _) = server("bytes");
        let whole = std::fs::read(d.join(FILE_TIMES)).unwrap();
        let clean = decode(&whole).unwrap();
        for i in 0..whole.len() {
            let mut b = whole.clone();
            b[i] ^= 1;
            // A length changed to one past the end reads as a cut, which the
            // head and the missing close show.
            let same = decode(&b).is_ok_and(|t| t.head == clean.head && t.torn == 0);
            assert!(!same, "byte {i} changed and nothing said so");
        }
        for end in HEADER_LEN..whole.len() {
            let t = decode(&whole[..end]).unwrap();
            assert!(!t.closed && t.head != clean.head, "cut at {end}");
        }
        assert!(decode(&whole[..HEADER_LEN - 1]).is_err());
        let mut more = whole;
        more.push(0);
        assert!(decode(&more).unwrap_err().to_string().contains("closes"));
        std::fs::remove_dir_all(d).unwrap();
    }

    /// Frames a writer would never make are written by hand through it, so
    /// their digests hold and only the reader's own rule can refuse them.
    #[test]
    fn frames_that_contradict_themselves_are_refused() {
        let far = u64::MAX;
        let refused = |name: &str, side: Side, said: &[What], word: &str| {
            let d = dir(name);
            let mut w = Writer::create(&d, side, Digest32::ZERO).unwrap();
            for s in said {
                w.append(s).unwrap();
            }
            let e = read(&d).unwrap_err().to_string();
            assert!(e.contains(word), "{name}: {e}");
            std::fs::remove_dir_all(d).unwrap();
        };
        let h = Side::Harness;
        refused("place", h, &[call(2, 0, vec![])], "out of its place");
        refused("future", h, &[call(1, 0, vec![far])], "go back");
        refused("order", h, &[call(1, 5, vec![1])], "go back");
        refused("side", h, &[What::Ended { ticket: 1 }], "other side");
        refused("side2", Side::Server, &[call(1, 0, vec![])], "other side");
        let What::Call(mut c) = call(1, 0, vec![1]) else {
            unreachable!()
        };
        c.how = How::AnsweredWhole;
        refused("whole", h, &[What::Call(c)], "no stream");
    }

    #[test]
    fn a_failure_ends_the_log_and_is_said_every_time() {
        let d = dir("full");
        let mut w = Writer::create(&d, Side::Harness, Digest32::ZERO).unwrap();
        w.append(&call(1, 0, vec![])).unwrap();
        // A handle that cannot be written: the file opened to read.
        w.0.write_to(File::open(d.join(FILE_TIMES)).unwrap());
        let first = w.append(&call(2, 0, vec![])).unwrap_err();
        assert!(first.to_string().contains("no longer timed"), "{first}");
        assert_eq!(w.check().unwrap_err(), first);
        assert_eq!(w.append(&What::Closed).unwrap_err(), first);
        assert_eq!(w.close().unwrap_err(), first);
        assert_eq!(read(&d).unwrap().unwrap().frames.len(), 1);
        // And one log is written once.
        assert!(Writer::create(&d, Side::Harness, Digest32::ZERO).is_err());
        std::fs::remove_dir_all(d).unwrap();
    }

    /// Packet STEP-LEDGER. A log of version 1 reads as it did, and the two
    /// kinds version 2 added are no frames of it.
    #[test]
    fn a_version_1_log_still_reads_and_holds_no_new_kind() {
        let d = dir("v1");
        let old = [What::Admitted { ticket: 1 }, What::Ended { ticket: 1 }];
        let mut w = Writer::create_as(&d, Side::Server, Digest32([1; 32]), 1).unwrap();
        for s in &old {
            w.append(s).unwrap();
        }
        w.close().unwrap();
        let t = read(&d).unwrap().unwrap();
        assert_eq!(std::fs::read(d.join(FILE_TIMES)).unwrap()[12..14], [1, 0]);
        assert_eq!(t.frames.len(), 3);
        assert!(t.closed);
        let d = dir("v1-new-kind");
        let mut w = Writer::create_as(&d, Side::Server, Digest32([1; 32]), 1).unwrap();
        w.append(&What::Memory(Held::default())).unwrap();
        let e = read(&d).unwrap_err().to_string();
        assert!(e.contains("an unknown kind of frame"), "{e}");
        std::fs::remove_dir_all(&d).unwrap();
        // A version from after this build is refused by number.
        let d = dir("v3");
        let mut w = Writer::create_as(&d, Side::Server, Digest32([1; 32]), 3).unwrap();
        w.close().unwrap();
        let e = read(&d).unwrap_err().to_string();
        assert!(e.contains("version=3, known=1..=2"), "{e}");
        std::fs::remove_dir_all(d).unwrap();
    }

    /// A server's log as the writer of f79a6b8e made it, before the chain
    /// form was shared with `om-energy`.
    const PINNED: &str = "\
    6f6d2d74696d65732d6c6f670200010101010101010101010101010101010101010101010101010101010101010101a7\
    e3c9d3a20100003900000001000000000000002ce83e761e301e0f81cfa3820a102515213b783a36bce6b717a7d1abb6\
    875686b67600000000000001090000000000000003363478e704a3c887b9932f4698a2a645cd04d9e2c79fb19680d5a2\
    73db49e86e000000020000000000000003363478e704a3c887b9932f4698a2a645cd04d9e2c79fb19680d5a273db49e8\
    7693000000000000020100000000000000fbffffff020100000000000000020000000000000003000000000000000400\
    000000000000010000000900000000000000020000003a001e1bce46651ed564c3adb42be57bfb0b0cde9f49fbc0e851\
    1c7bf72e65456900000003000000000000003a001e1bce46651ed564c3adb42be57bfb0b0cde9f49fbc0e8511c7bf72e\
    654550a40000000000000601000000000000000500000000000000060000000000000007000000000000000800000000\
    00000009000000000000000a00000000000000d04cb9b7471a73a003030bd90bc935d493a2e7551bb27ea1e6fb909a21\
    fd1761540000000400000000000000d04cb9b7471a73a003030bd90bc935d493a2e7551bb27ea1e6fb909a21fd176199\
    b400000000000007020a0000000000000001020c000000000000000300000004000000010000000200000014e9b2afbc\
    bf8e60301b81adf32fb1aa13a3eee28f598e97e990d02ef501246139000000050000000000000014e9b2afbcbf8e6030\
    1b81adf32fb1aa13a3eee28f598e97e990d02ef501246120ca0000000000000309000000000000001dc7a43d28dc2068\
    178cbe91372927e13daed8079c335a866c43ba55492679dd3100000006000000000000001dc7a43d28dc2068178cbe91\
    372927e13daed8079c335a866c43ba55492679dd58d500000000000005f57a592dc6340e0dfa4263382906a4a7dc168a\
    ff4252b3241e648d219e0127ac";

    /// The header and every frame made again give the same bytes.
    #[test]
    fn the_bytes_of_a_log_are_the_ones_written_before() {
        let pinned: Vec<u8> = (0..PINNED.len() / 2)
            .map(|i| u8::from_str_radix(&PINNED[2 * i..2 * i + 2], 16).unwrap())
            .collect();
        let t = decode(&pinned).unwrap();
        assert!(t.closed && t.torn == 0 && t.frames.len() == 6);
        assert_eq!(t.frames[0].what, What::Admitted { ticket: 9 });
        let mut again = pinned[..HEADER_LEN].to_vec();
        let first_prev = &pinned[HEADER_LEN + 12..HEADER_LEN + 44];
        let mut prev = Digest32(first_prev.try_into().unwrap());
        for f in &t.frames {
            let mut payload = Vec::new();
            encode_what(&f.what, &mut payload).unwrap();
            let (bytes, digest) = chain::frame(FORM, f.seq, prev, f.at, &payload);
            again.extend_from_slice(&bytes);
            prev = digest;
        }
        assert_eq!(again, pinned);
        assert_eq!(t.head, prev);
    }

    #[test]
    fn a_count_past_the_frame_allocates_nothing() {
        let mut c = Cut::new(FORM, &[0xff, 0xff, 0x0f, 0, 1, 2], 0);
        assert!(count(&mut c, 8).is_err());
    }

    /// Bytes of an unclosed server's log of no frame, and its head.
    fn begun(name: &str) -> (Vec<u8>, Digest32) {
        let d = dir(name);
        Writer::create(&d, Side::Server, Digest32::ZERO).unwrap();
        let bytes = std::fs::read(d.join(FILE_TIMES)).unwrap();
        std::fs::remove_dir_all(d).unwrap();
        let head = decode(&bytes).unwrap().head;
        (bytes, head)
    }

    #[test]
    fn a_frame_is_as_long_as_its_kinds_allow() {
        // The longest body: a step of the most tokens.
        const LONGEST: u32 = 49 + 128 + (1 << 20) * 12;
        let (header, _) = begun("lengths");
        let with = |len: u32| decode(&[&header[..], &len.to_le_bytes()].concat());
        for out in [0, 48, LONGEST + 1] {
            let e = with(out).unwrap_err().to_string();
            assert!(e.contains("out of range"), "{out}: {e}");
        }
        for within in [49, LONGEST] {
            assert_eq!(with(within).unwrap().torn, 4, "{within}");
        }
    }

    #[test]
    fn readings_may_stand_still_and_may_not_go_back() {
        let (header, head) = begun("readings");
        // Frames of kind 3, a ticket, which close nothing.
        let ended = [3, 0, 0, 0, 0, 0, 0, 0, 0];
        let two = |first: u64, second: u64| {
            let (a, prev) = chain::frame(FORM, 1, head, first, &ended);
            let (b, _) = chain::frame(FORM, 2, prev, second, &ended);
            decode(&[&header[..], &a, &b].concat())
        };
        assert_eq!(two(7, 7).unwrap().frames.len(), 2);
        let e = two(7, 6).unwrap_err().to_string();
        assert!(e.contains("a reading goes back"), "{e}");
        let mut other = header;
        other[0] ^= 1;
        let e = decode(&other).unwrap_err().to_string();
        assert!(e.contains("does not start"), "{e}");
    }

    #[test]
    fn a_harness_log_gives_its_calls_back() {
        let d = dir("calls");
        let mut w = Writer::create(&d, Side::Harness, Digest32::ZERO).unwrap();
        let What::Call(mut whole) = call(2, 0, vec![]) else {
            unreachable!()
        };
        whole.how = How::AnsweredWhole;
        let first = call(1, 0, vec![1, 2]);
        w.append(&first).unwrap();
        w.append(&What::Call(whole.clone())).unwrap();
        w.close().unwrap();
        let t = read(&d).unwrap().unwrap();
        let got: Vec<What> = t.calls().map(|(_, c)| What::Call(c.clone())).collect();
        assert_eq!(got, [first, What::Call(whole)]);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_writer_reads_the_time_since_it_was_made() {
        let d = dir("clock");
        let w = Writer::create(&d, Side::Server, Digest32::ZERO).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        assert!(w.now() >= 2_000_000);
        let later = Instant::now() + std::time::Duration::from_secs(1);
        assert!(w.reading(later) >= 1_000_000_000);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_log_is_written_to_the_bound_and_no_further() {
        // A closing frame: its length, 49 bytes and its digest.
        const FRAME: u64 = 4 + 49 + 32;
        for (room, fits) in [(FRAME, true), (FRAME - 1, false)] {
            let d = dir("bound");
            let mut w = Writer::create(&d, Side::Server, Digest32::ZERO).unwrap();
            w.0.length(chain::LARGEST_LOG - room);
            match w.close() {
                Ok(_) => assert!(fits),
                Err(e) => assert!(
                    !fits && e.to_string().contains("longer than is read"),
                    "{e}"
                ),
            }
            std::fs::remove_dir_all(d).unwrap();
        }
    }

    #[test]
    fn counts_are_held_to_the_most_a_frame_may_say() {
        let most = 1usize << 20;
        let mut out = Vec::new();
        assert!(put_len(&mut out, most, "tokens").is_ok());
        assert!(put_len(&mut out, most + 1, "tokens").is_err());
        let said = |n: usize, each: usize, rest: usize| {
            let mut bytes = (n as u32).to_le_bytes().to_vec();
            bytes.resize(4 + rest, 0);
            count(&mut Cut::new(FORM, &bytes, 0), each).ok()
        };
        assert_eq!(said(most, 0, 0), Some(most));
        assert_eq!(said(most + 1, 0, 0), None);
        assert_eq!(said(3, 8, 24), Some(3));
        assert_eq!(said(3, 8, 23), None);
        // Version 1 has no frame of stages.
        let d = dir("v1-stages");
        let mut w = Writer::create_as(&d, Side::Server, Digest32::ZERO, 1).unwrap();
        let stages = Stages {
            planned: 1,
            submit: 2,
            wait: 3,
            record: 4,
            apply: 5,
            journal: 6,
        };
        w.append(&What::Stages { plan: 1, stages }).unwrap();
        let e = read(&d).unwrap_err().to_string();
        assert!(e.contains("an unknown kind of frame"), "{e}");
        std::fs::remove_dir_all(d).unwrap();
    }
}
