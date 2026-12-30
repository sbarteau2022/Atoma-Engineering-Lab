//! A run's events log, `RUN/edge/events.log` (packet EDGE-3, ONE_MIND.md
//! §3.4.2.1): the stream is a file.
//!
//! Every event the edge sends a client is first an entry of this log, synced
//! to disk, so a client that reads live, one that reconnects with
//! `Last-Event-ID` and the replay viewer a year later read the same bytes:
//! there is no retention window and no gap to report. What is built here is
//! the log: its encoding, the one appender, the verified reader and the
//! resume rule. [`crate::record`] fills it from a closed run's own logs, and
//! [`crate::live`] appends to it while a coordinated run the edge started goes
//! on.
//!
//! ```text
//! file   = magic "om-ares-events" version:u16 (1) frame*
//! frame  = len:u32 payload[len] digest[32]
//! payload = seq:u64 prev[32] event        (all integers little-endian)
//! digest = SHA-256("om-ares-events-v1" || payload)
//! ```
//!
//! `event` is the JSON of one [`RunEvent`] exactly as [`to_json`] writes it,
//! and its `seq` is the frame's. `seq` counts from 0; `prev` is the previous
//! frame's digest, 32 zero bytes for the first. The reader refuses, naming
//! the entry and the byte offset: another magic or version, a seq out of
//! order, a broken chain, a digest that does not match, an event that does
//! not read, or reads and is not written the same way back, or carries
//! another seq. A frame cut short at the end of the file is a torn append
//! (the process died before the sync); the appender cuts it when it opens
//! the log and appends a `cut` event with the number of bytes and their
//! digest, so the file itself says it was cut. The event that was torn was
//! never sent: the edge sends an event only after its append is synced.
//!
//! The chain alone does not show that a log is whole: one that lost its
//! newest frames still verifies. So a finished run's log ends in one `end`
//! event whose receipt is the head of the run's own record, nothing may
//! follow it, and [`Verified::end`] is `None` for every log without one. A
//! reader must show such a log as not closed, never as finished. What this
//! does not show: that the head named is the run's real one, or that an
//! event's receipt stands in its source log. [`crate::record`] fills the log
//! from the run's own record and checks it against that record. A crash after the torn
//! frame is removed and before its `cut` event is on disk loses the trace.
//!
//! The file is opened by `om_private::append_own`: made 0600, and refused
//! when it is a link, not a regular file, another account's or has a second
//! name. The folder it stands in is the caller's to keep (`om_private::keep`).
//! The appender holds the file's lock while it lives, so a second one is
//! refused rather than writing between the first one's frames.
//!
//! Provenance: written in this repository (packet EDGE-3, 2026-12-24). No
//! source file is carried.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use om_private::Kept;
use sha2::{Digest as _, Sha256};

use crate::view::{from_json, to_json, Digest, EventBody, EventSource, RunEvent};

pub const EVENTS_MAGIC: &[u8; 14] = b"om-ares-events";
pub const EVENTS_VERSION: u16 = 1;
const DOMAIN: &[u8] = b"om-ares-events-v1";
const CUT_DOMAIN: &[u8] = b"om-ares-events-cut-v1";
const HEADER: usize = 16;
/// The largest event a frame holds. The longest is a seat act that answers
/// with 16 KiB of text (`om_harness`'s bound for a bus text), which JSON can
/// write in six bytes for one, so 96 KiB and the event around it.
pub const MAX_EVENT_BYTES: usize = 128 * 1024;

/// Why a log was refused: the entry (when one is at fault), the byte offset
/// of what could not be accepted, and what.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventsError {
    pub entry: Option<u64>,
    pub offset: u64,
    pub what: String,
}

impl std::fmt::Display for EventsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.entry {
            Some(e) => write!(
                f,
                "edge.events: {} (entry={e}, offset={})",
                self.what, self.offset
            ),
            None => write!(f, "edge.events: {} (offset={})", self.what, self.offset),
        }
    }
}

impl std::error::Error for EventsError {}

fn refused(entry: Option<u64>, offset: u64, what: impl Into<String>) -> EventsError {
    EventsError {
        entry,
        offset,
        what: what.into(),
    }
}

fn io(path: &Path, what: &str, e: std::io::Error) -> EventsError {
    refused(None, 0, format!("{what} {}: {e}", path.display()))
}

fn digest_in(domain: &[u8], bytes: &[u8]) -> Digest {
    let mut h = Sha256::new();
    h.update(domain);
    h.update(bytes);
    Digest(h.finalize().into())
}

fn frame_digest(payload: &[u8]) -> Digest {
    digest_in(DOMAIN, payload)
}

/// What the log's own two events must hold: an `end` shows the head it names,
/// and a `cut` comes from the edge (and nothing else does).
fn own_rule(event: &RunEvent) -> Result<(), String> {
    let edge = event.source == EventSource::Edge;
    match &event.body {
        EventBody::Cut { bytes } if !edge || *bytes == 0 => {
            Err("a cut event names the edge and at least one byte".into())
        }
        EventBody::Cut { .. } => Ok(()),
        _ if edge => Err("only a cut event comes from the edge itself".into()),
        EventBody::End { head } if *head != event.receipt => {
            Err("the end event's receipt is not the head it names".into())
        }
        _ => Ok(()),
    }
}

/// What a whole read found: the events, the head (the last frame's digest,
/// zero for an empty log) and where the last whole frame ends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified {
    pub events: Vec<RunEvent>,
    pub head: Digest,
    /// The head of the run's own record, from the `end` event. `None`: this
    /// log is not closed, and what was read may be the start of a longer one.
    pub end: Option<Digest>,
    /// Bytes of whole frames, header included.
    pub whole: u64,
    /// Bytes after them: a frame cut short (0 when the log ends cleanly).
    pub torn: u64,
}

/// Reads and checks every frame of `bytes`.
pub fn verify(bytes: &[u8]) -> Result<Verified, EventsError> {
    if bytes.len() < HEADER || &bytes[..14] != EVENTS_MAGIC {
        return Err(refused(None, 0, "not an events log (magic)"));
    }
    let version = u16::from_le_bytes([bytes[14], bytes[15]]);
    if version != EVENTS_VERSION {
        return Err(refused(
            None,
            14,
            format!("version {version}; this reader reads {EVENTS_VERSION}"),
        ));
    }
    let mut at = HEADER;
    let mut events = Vec::new();
    let mut head = Digest([0; 32]);
    let mut end = None;
    loop {
        let seq = events.len() as u64;
        let rest = &bytes[at..];
        if rest.is_empty() {
            return Ok(Verified {
                events,
                head,
                end,
                whole: at as u64,
                torn: 0,
            });
        }
        if end.is_some() {
            return Err(refused(
                Some(seq),
                at as u64,
                format!("{} bytes after the end event", rest.len()),
            ));
        }
        let torn = || {
            Ok(Verified {
                events: events.clone(),
                head,
                end,
                whole: at as u64,
                torn: rest.len() as u64,
            })
        };
        if rest.len() < 4 {
            return torn();
        }
        let len = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
        if !(8 + 32 + 2..=8 + 32 + MAX_EVENT_BYTES).contains(&len) {
            return Err(refused(
                Some(seq),
                at as u64,
                format!(
                    "a frame of {len} bytes; a frame holds 42 to {}",
                    40 + MAX_EVENT_BYTES
                ),
            ));
        }
        if rest.len() < 4 + len + 32 {
            return torn();
        }
        let payload = &rest[4..4 + len];
        let digest = Digest(rest[4 + len..4 + len + 32].try_into().unwrap());
        if frame_digest(payload) != digest {
            return Err(refused(
                Some(seq),
                at as u64,
                "the frame's digest does not match it",
            ));
        }
        let got_seq = u64::from_le_bytes(payload[..8].try_into().unwrap());
        if got_seq != seq {
            return Err(refused(
                Some(seq),
                at as u64 + 4,
                format!("seq {got_seq} where {seq} is next"),
            ));
        }
        let prev = Digest(payload[8..40].try_into().unwrap());
        if prev != head {
            return Err(refused(
                Some(seq),
                at as u64 + 12,
                "prev is not the previous frame's digest",
            ));
        }
        let json = &payload[40..];
        let event: RunEvent = from_json(json).map_err(|e| {
            refused(
                Some(seq),
                at as u64 + 44,
                format!("the event does not read: {e}"),
            )
        })?;
        if event.seq != seq {
            return Err(refused(
                Some(seq),
                at as u64 + 44,
                format!("the event says seq {} in frame {seq}", event.seq),
            ));
        }
        if to_json(&event) != json {
            return Err(refused(
                Some(seq),
                at as u64 + 44,
                "the event is not in the one form the edge writes",
            ));
        }
        own_rule(&event).map_err(|e| refused(Some(seq), at as u64 + 44, e))?;
        if let EventBody::End { head } = &event.body {
            end = Some(*head);
        }
        events.push(event);
        head = digest;
        at += 4 + len + 32;
    }
}

/// The events after the one a client last read (`Last-Event-ID`), or all of
/// them when it sent none. The id must be a decimal `seq` of this log with
/// no leading zero, at most its last; anything else is refused (400), never
/// answered with an empty stream.
pub fn after<'a>(
    events: &'a [RunEvent],
    last_event_id: Option<&str>,
) -> Result<&'a [RunEvent], String> {
    let Some(id) = last_event_id else {
        return Ok(events);
    };
    let canonical = !id.is_empty()
        && id.bytes().all(|b| b.is_ascii_digit())
        && (id == "0" || !id.starts_with('0'));
    let seq: Option<u64> = if canonical { id.parse().ok() } else { None };
    match seq {
        Some(s) if s < events.len() as u64 => Ok(&events[s as usize + 1..]),
        Some(s) => Err(format!(
            "Last-Event-ID {s} is past this run's last event ({})",
            match events.len() {
                0 => "it has none".to_string(),
                n => (n - 1).to_string(),
            }
        )),
        None => Err(format!("Last-Event-ID {id:?} is not a decimal seq")),
    }
}

/// The one appender of a run's events log.
pub struct EventsLog {
    path: PathBuf,
    file: File,
    head: Digest,
    next: u64,
    /// Why no more events may be appended: the log has its end, or an append
    /// failed and may have left part of a frame.
    shut: Option<&'static str>,
}

/// A process that is being started holds a copy of every open file for a
/// moment, and the lock is the file's: given back here, it does not wait for
/// that copy to close.
impl Drop for EventsLog {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

fn own(path: &Path) -> Result<(File, Kept), EventsError> {
    om_private::append_own(path).map_err(|e| refused(None, 0, e))
}

/// Takes the file's lock, or refuses: another appender has the log.
fn alone(file: &File, path: &Path) -> Result<(), EventsError> {
    file.try_lock().map_err(|e| match e {
        std::fs::TryLockError::WouldBlock => refused(
            None,
            0,
            format!("another appender holds {}", path.display()),
        ),
        std::fs::TryLockError::Error(e) => io(path, "cannot lock", e),
    })
}

fn sync_dir(path: &Path) -> Result<(), EventsError> {
    let dir = path.parent().unwrap_or(Path::new("."));
    File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(|e| io(dir, "cannot sync", e))
}

impl EventsLog {
    /// A new, empty log at `path`; refuses a file that is there.
    pub fn create(path: &Path) -> Result<EventsLog, EventsError> {
        if std::fs::symlink_metadata(path).is_ok() {
            return Err(refused(
                None,
                0,
                format!("something stands at {} already", path.display()),
            ));
        }
        let (mut file, kept) = own(path)?;
        if kept != Kept::Made {
            return Err(refused(
                None,
                0,
                format!("{} was made by something else meanwhile", path.display()),
            ));
        }
        alone(&file, path)?;
        let mut header = EVENTS_MAGIC.to_vec();
        header.extend_from_slice(&EVENTS_VERSION.to_le_bytes());
        file.write_all(&header)
            .and_then(|_| file.sync_all())
            .map_err(|e| io(path, "cannot write", e))?;
        sync_dir(path)?;
        Ok(EventsLog {
            path: path.to_path_buf(),
            file,
            head: Digest([0; 32]),
            next: 0,
            shut: None,
        })
    }

    /// The log at `path`, every frame checked. A torn last frame is cut and
    /// a `cut` event appended in its place; any other fault refuses the open.
    /// What is returned holds that event, with `torn` the bytes removed.
    pub fn open(path: &Path) -> Result<(EventsLog, Verified), EventsError> {
        // `append_own` makes what is missing, and a missing log is refused.
        std::fs::symlink_metadata(path).map_err(|e| io(path, "cannot read", e))?;
        let (file, _) = own(path)?;
        // Read under the lock: what is checked is what is appended to.
        alone(&file, path)?;
        let bytes = std::fs::read(path).map_err(|e| io(path, "cannot read", e))?;
        let mut v = verify(&bytes)?;
        if v.torn > 0 {
            file.set_len(v.whole)
                .map_err(|e| io(path, "cannot cut the torn frame of", e))?;
        }
        let mut log = EventsLog {
            path: path.to_path_buf(),
            file,
            head: v.head,
            next: v.events.len() as u64,
            shut: v.end.map(|_| "the log has its end event"),
        };
        if v.torn > 0 {
            let cut = log.append(
                EventSource::Edge,
                digest_in(CUT_DOMAIN, &bytes[v.whole as usize..]),
                EventBody::Cut { bytes: v.torn },
            )?;
            log.file
                .sync_all()
                .map_err(|e| io(path, "cannot sync the cut of", e))?;
            v.events.push(cut);
            v.head = log.head;
            v.whole = log
                .file
                .metadata()
                .map_err(|e| io(path, "cannot read the length of", e))?
                .len();
        }
        Ok((log, v))
    }

    /// The digest of the last frame (zero while the log is empty).
    pub fn head(&self) -> Digest {
        self.head
    }

    /// The seq the next event gets.
    pub fn next_seq(&self) -> u64 {
        self.next
    }

    /// Appends one event, synced, and returns it as it may now be sent.
    pub fn append(
        &mut self,
        source: EventSource,
        receipt: Digest,
        body: EventBody,
    ) -> Result<RunEvent, EventsError> {
        if let Some(why) = self.shut {
            return Err(refused(
                Some(self.next),
                0,
                format!("no event may be appended: {why}"),
            ));
        }
        let event = RunEvent {
            seq: self.next,
            source,
            receipt,
            body,
        };
        own_rule(&event).map_err(|e| refused(Some(self.next), 0, e))?;
        let json = to_json(&event);
        if json.len() > MAX_EVENT_BYTES {
            return Err(refused(
                Some(self.next),
                0,
                format!(
                    "an event of {} bytes; at most {MAX_EVENT_BYTES}",
                    json.len()
                ),
            ));
        }
        let mut payload = Vec::with_capacity(40 + json.len());
        payload.extend_from_slice(&self.next.to_le_bytes());
        payload.extend_from_slice(&self.head.0);
        payload.extend_from_slice(&json);
        let digest = frame_digest(&payload);
        let mut frame = Vec::with_capacity(4 + payload.len() + 32);
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(&payload);
        frame.extend_from_slice(&digest.0);
        self.shut = Some("an append failed; open the log again");
        self.file
            .write_all(&frame)
            .and_then(|_| self.file.sync_data())
            .map_err(|e| io(&self.path, "cannot append to", e))?;
        self.shut =
            matches!(event.body, EventBody::End { .. }).then_some("the log has its end event");
        self.head = digest;
        self.next += 1;
        Ok(event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::SeatAct;

    fn d(b: u8) -> Digest {
        Digest([b; 32])
    }

    fn dir() -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "om-ares-events-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    /// The copy a process that is being started holds does not keep the next
    /// one out.
    #[test]
    fn a_log_s_lock_goes_with_it_though_a_copy_of_its_file_is_open() {
        let path = dir().join("events.log");
        let log = EventsLog::create(&path).unwrap();
        let copy = log.file.try_clone().unwrap();
        assert!(EventsLog::open(&path).is_err());
        drop(log);
        EventsLog::open(&path).unwrap();
        drop(copy);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    fn three(path: &Path) -> Vec<RunEvent> {
        let mut log = EventsLog::create(path).unwrap();
        vec![
            log.append(
                EventSource::Loop,
                d(1),
                EventBody::LoopEntry {
                    entry: "open".into(),
                    prev: d(0),
                },
            )
            .unwrap(),
            log.append(
                EventSource::Seat,
                d(2),
                EventBody::SeatAct {
                    act: SeatAct::Cancel {
                        agent: "child-1".into(),
                    },
                    principal: d(7),
                },
            )
            .unwrap(),
            log.append(EventSource::Loop, d(3), EventBody::End { head: d(3) })
                .unwrap(),
        ]
    }

    #[test]
    fn what_is_appended_is_what_a_reader_and_a_reconnect_read() {
        let p = dir().join("events.log");
        let sent = three(&p);
        assert_eq!(sent.iter().map(|e| e.seq).collect::<Vec<_>>(), [0, 1, 2]);
        let v = verify(&std::fs::read(&p).unwrap()).unwrap();
        assert_eq!(v.events, sent);
        assert_eq!(v.torn, 0);
        assert_eq!(v.end, Some(d(3)));
        assert_eq!(after(&v.events, None).unwrap(), &sent[..]);
        assert_eq!(after(&v.events, Some("0")).unwrap(), &sent[1..]);
        assert_eq!(after(&v.events, Some("2")).unwrap(), &[] as &[RunEvent]);
        for bad in ["3", "01", "-1", "", " 1", "x"] {
            assert!(after(&v.events, Some(bad)).is_err(), "{bad:?} was taken");
        }
        let (log, again) = EventsLog::open(&p).unwrap();
        assert_eq!(again, v);
        assert_eq!(log.next_seq(), 3);
        assert_eq!(log.head(), v.head);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn a_torn_append_is_cut_and_the_log_says_so_itself() {
        let p = dir().join("events.log");
        let sent = three(&p);
        let whole = std::fs::read(&p).unwrap();
        let second = verify(&whole[..whole.len() - 1]).unwrap().whole as usize;
        for cut in [1, 3, 4, 20, 60] {
            std::fs::write(&p, &whole[..whole.len() - cut]).unwrap();
            let gone = (whole.len() - cut - second) as u64;
            let (mut log, v) = EventsLog::open(&p).unwrap();
            assert_eq!(v.events[..2], sent[..2]);
            assert_eq!(v.torn, gone);
            assert_eq!(v.end, None, "a log cut short read as finished");
            assert_eq!(v.events[2].source, EventSource::Edge);
            assert_eq!(v.events[2].body, EventBody::Cut { bytes: gone });
            assert_eq!(
                v.events[2].receipt,
                digest_in(CUT_DOMAIN, &whole[second..whole.len() - cut])
            );
            assert_eq!(log.next_seq(), 3);
            log.append(EventSource::Loop, d(3), EventBody::End { head: d(3) })
                .unwrap();
            drop(log);
            let after = verify(&std::fs::read(&p).unwrap()).unwrap();
            assert_eq!(after.events.len(), 4);
            assert_eq!(after.events[..3], v.events[..]);
            assert_eq!((after.torn, after.end), (0, Some(d(3))));
        }
    }

    #[test]
    fn a_log_that_lost_its_newest_frames_is_never_read_as_finished() {
        let p = dir().join("events.log");
        three(&p);
        let whole = std::fs::read(&p).unwrap();
        for n in HEADER..whole.len() {
            let v = verify(&whole[..n]).unwrap();
            assert_eq!(v.end, None, "the first {n} bytes read as a finished run");
        }
    }

    #[test]
    fn nothing_follows_the_end_and_the_logs_own_events_keep_their_rule() {
        let p = dir().join("events.log");
        three(&p);
        let whole = std::fs::read(&p).unwrap();
        let entry = || EventBody::CoordEntry {
            entry: "close".into(),
        };
        let (mut log, _) = EventsLog::open(&p).unwrap();
        let e = log.append(EventSource::Coord, d(4), entry()).unwrap_err();
        assert!(e.what.contains("has its end event"), "{e}");
        drop(log);
        // One byte after the end is refused, not cut away as a torn append.
        let mut more = whole.clone();
        more.push(0);
        std::fs::write(&p, &more).unwrap();
        let e = EventsLog::open(&p).err().unwrap();
        assert!(e.what.contains("after the end event"), "{e}");
        assert_eq!(std::fs::read(&p).unwrap(), more, "a refused open wrote");

        let q = p.with_file_name("other.log");
        let mut log = EventsLog::create(&q).unwrap();
        for (source, receipt, body) in [
            (EventSource::Loop, d(1), EventBody::End { head: d(2) }),
            (EventSource::Loop, d(1), EventBody::Cut { bytes: 5 }),
            (EventSource::Edge, d(1), EventBody::Cut { bytes: 0 }),
            (EventSource::Edge, d(1), entry()),
        ] {
            assert!(
                log.append(source, receipt, body.clone()).is_err(),
                "{body:?}"
            );
        }
        assert_eq!(log.next_seq(), 0);
        log.append(EventSource::Coord, d(4), entry()).unwrap();
        assert_eq!(verify(&std::fs::read(&q).unwrap()).unwrap().events.len(), 1);
    }

    #[test]
    fn after_a_failed_append_the_log_takes_no_more() {
        let p = dir().join("events.log");
        three(&p);
        let mut log = EventsLog {
            path: p.clone(),
            file: File::open(&p).unwrap(), // read only: the write fails
            head: d(0),
            next: 0,
            shut: None,
        };
        let entry = || EventBody::CoordEntry {
            entry: "close".into(),
        };
        let e = log.append(EventSource::Coord, d(4), entry()).unwrap_err();
        assert!(e.what.contains("cannot append"), "{e}");
        let e = log.append(EventSource::Coord, d(4), entry()).unwrap_err();
        assert!(e.what.contains("open the log again"), "{e}");
    }

    #[test]
    fn a_second_appender_is_refused_while_the_first_lives() {
        let p = dir().join("events.log");
        let mut log = EventsLog::create(&p).unwrap();
        let e = EventsLog::open(&p).err().unwrap();
        assert!(e.what.contains("another appender holds"), "{e}");
        let entry = EventBody::CoordEntry {
            entry: "open".into(),
        };
        log.append(EventSource::Coord, d(4), entry).unwrap();
        drop(log);
        assert_eq!(EventsLog::open(&p).unwrap().1.events.len(), 1);
    }

    #[test]
    fn every_byte_changed_in_a_whole_log_is_refused() {
        let p = dir().join("events.log");
        three(&p);
        let whole = std::fs::read(&p).unwrap();
        for i in 0..whole.len() {
            let mut bad = whole.clone();
            bad[i] ^= 0x01;
            // A changed length can make the last frame read as cut short,
            // which is a torn tail, not a whole log; that is still refused
            // as the same log, because fewer events come back.
            match verify(&bad) {
                Err(_) => {}
                Ok(v) => assert!(v.events.len() < 3, "byte {i} changed and all three read"),
            }
        }
    }

    #[test]
    fn a_frame_out_of_order_or_unchained_is_refused_by_entry() {
        let p = dir().join("events.log");
        three(&p);
        let whole = std::fs::read(&p).unwrap();
        // Drop the first frame: the second then sits at seq 0's place.
        let len0 = u32::from_le_bytes(whole[16..20].try_into().unwrap()) as usize;
        let mut cut = whole[..16].to_vec();
        cut.extend_from_slice(&whole[16 + 4 + len0 + 32..]);
        let e = verify(&cut).unwrap_err();
        assert_eq!(e.entry, Some(0));
        assert!(e.what.contains("seq 1 where 0 is next"), "{e}");
        assert!(EventsLog::create(&p).is_err(), "create over a log");
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_not_opened() {
        let d = dir();
        let p = d.join("events.log");
        three(&p);
        let l = d.join("link.log");
        std::os::unix::fs::symlink(&p, &l).unwrap();
        let e = EventsLog::open(&l).err().unwrap();
        assert!(e.what.contains("not a regular file"), "{e}");
        assert!(EventsLog::create(&l).is_err(), "create through a link");
        assert!(EventsLog::open(&d.join("none.log")).is_err());
        assert!(!d.join("none.log").exists(), "a refused open made a file");
        std::fs::hard_link(&p, d.join("second.log")).unwrap();
        let e = EventsLog::open(&p).err().unwrap();
        assert!(e.what.contains("second name"), "{e}");
    }

    /// A whole log of these payloads, each under its own right digest.
    fn framed(payloads: &[&[u8]]) -> Vec<u8> {
        let mut b = EVENTS_MAGIC.to_vec();
        b.extend_from_slice(&EVENTS_VERSION.to_le_bytes());
        for p in payloads {
            b.extend_from_slice(&(p.len() as u32).to_le_bytes());
            b.extend_from_slice(p);
            b.extend_from_slice(&frame_digest(p).0);
        }
        b
    }

    fn payload(seq: u64, prev: Digest, json: &[u8]) -> Vec<u8> {
        [&seq.to_le_bytes()[..], &prev.0, json].concat()
    }

    /// What is wrong is said with the entry and the byte where it is: the
    /// frame starts at 16, its seq at 20, its prev at 28, its event at 60.
    #[test]
    fn a_fault_in_a_frame_is_said_with_its_byte() {
        let event = |seq, source, body| {
            to_json(&RunEvent {
                seq,
                source,
                receipt: d(1),
                body,
            })
        };
        let entry = || EventBody::CoordEntry {
            entry: "close".into(),
        };
        let good = event(0, EventSource::Coord, entry());
        let spaced = [b" ".as_slice(), &good].concat();
        let other_seq = event(1, EventSource::Coord, entry());
        let not_the_edge = event(0, EventSource::Edge, entry());
        for (p, offset, what) in [
            (payload(1, d(0), &good), 20, "seq 1 where 0 is next"),
            (
                payload(0, d(2), &good),
                28,
                "prev is not the previous frame's digest",
            ),
            (payload(0, d(0), b"{}"), 60, "the event does not read: "),
            (
                payload(0, d(0), &other_seq),
                60,
                "the event says seq 1 in frame 0",
            ),
            (
                payload(0, d(0), &spaced),
                60,
                "the event is not in the one form the edge writes",
            ),
            (
                payload(0, d(0), &not_the_edge),
                60,
                "only a cut event comes from the edge itself",
            ),
        ] {
            let e = verify(&framed(&[&p])).unwrap_err().to_string();
            assert!(e.starts_with(&format!("edge.events: {what}")), "{e}");
            assert!(e.ends_with(&format!("(entry=0, offset={offset})")), "{e}");
        }
        assert_eq!(
            verify(b"").unwrap_err().to_string(),
            "edge.events: not an events log (magic) (offset=0)"
        );
    }

    /// A frame holds 42 bytes at least and 40 and the largest event at most.
    /// Four bytes are enough to read a length.
    #[test]
    fn a_frame_has_a_length_between_two_bounds() {
        let cut = |len: usize| [framed(&[]), (len as u32).to_le_bytes().to_vec()].concat();
        for len in [42, 40 + MAX_EVENT_BYTES] {
            assert_eq!(verify(&cut(len)).unwrap().torn, 4, "{len}");
        }
        for len in [0, 41, 41 + MAX_EVENT_BYTES] {
            let e = verify(&cut(len)).unwrap_err();
            assert!(e.what.starts_with("a frame of "), "{len}: {e}");
        }
    }

    #[test]
    fn an_event_of_the_largest_size_is_taken_and_one_byte_more_is_not() {
        let p = dir().join("events.log");
        let mut log = EventsLog::create(&p).unwrap();
        let entry = |n: usize| EventBody::CoordEntry {
            entry: "a".repeat(n),
        };
        let around = to_json(&RunEvent {
            seq: 0,
            source: EventSource::Coord,
            receipt: d(1),
            body: entry(0),
        })
        .len();
        let most = MAX_EVENT_BYTES - around;
        let e = log
            .append(EventSource::Coord, d(1), entry(most + 1))
            .unwrap_err();
        assert!(e.what.contains("at most"), "{e}");
        log.append(EventSource::Coord, d(1), entry(most)).unwrap();
        drop(log);
        // A whole log is not written when it is opened.
        let then = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1);
        let file = std::fs::OpenOptions::new().append(true).open(&p).unwrap();
        file.set_modified(then).unwrap();
        assert_eq!(EventsLog::open(&p).unwrap().1.events.len(), 1);
        assert_eq!(std::fs::metadata(&p).unwrap().modified().unwrap(), then);
        // A directory that is not there cannot be synced.
        assert!(sync_dir(Path::new("/nonexistent/events.log")).is_err());
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }
}
