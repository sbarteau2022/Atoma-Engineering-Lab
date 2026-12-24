//! A run's events log, `RUN/edge/events.log` (packet EDGE-3, ONE_MIND.md
//! §3.4.2.1): the stream is a file.
//!
//! Every event the edge sends a client is first an entry of this log, synced
//! to disk, so a client that reads live, one that reconnects with
//! `Last-Event-ID` and the replay viewer a year later read the same bytes:
//! there is no retention window and no gap to report. What is built here is
//! the log: its encoding, the one appender, the verified reader and the
//! resume rule. What fills it from a run's own logs (loop entries, the
//! coordinator's chain and taps, engine calls through the seal) comes with
//! the listener.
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
//! the log and says how many bytes it cut. That event was never sent: the
//! edge sends an event only after its append is synced.
//!
//! Files are created 0600 and opened only when they are a regular file, not
//! a link. When PR 220 merges this moves to `om_private::append_own`, which
//! holds that rule for every log of the repository.
//!
//! Provenance: written in this repository (packet EDGE-3, 2026-12-24). No
//! source file is carried.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest as _, Sha256};

use crate::view::{from_json, to_json, Digest, EventBody, EventSource, RunEvent};

pub const EVENTS_MAGIC: &[u8; 14] = b"om-ares-events";
pub const EVENTS_VERSION: u16 = 1;
const DOMAIN: &[u8] = b"om-ares-events-v1";
const HEADER: usize = 16;
/// The largest event a frame holds: a seat nudge is at most 4 KiB of text
/// (the coordinator's bound), so this leaves room for every view and no more.
pub const MAX_EVENT_BYTES: usize = 64 * 1024;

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

fn frame_digest(payload: &[u8]) -> Digest {
    let mut h = Sha256::new();
    h.update(DOMAIN);
    h.update(payload);
    Digest(h.finalize().into())
}

/// What a whole read found: the events, the head (the last frame's digest,
/// zero for an empty log) and where the last whole frame ends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified {
    pub events: Vec<RunEvent>,
    pub head: Digest,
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
    loop {
        let seq = events.len() as u64;
        let rest = &bytes[at..];
        if rest.is_empty() {
            return Ok(Verified {
                events,
                head,
                whole: at as u64,
                torn: 0,
            });
        }
        let torn = || {
            Ok(Verified {
                events: events.clone(),
                head,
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
}

fn regular(path: &Path) -> Result<(), EventsError> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| io(path, "cannot stat", e))?;
    if !meta.file_type().is_file() {
        return Err(refused(
            None,
            0,
            format!("{} is not a regular file", path.display()),
        ));
    }
    Ok(())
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
        let mut opts = OpenOptions::new();
        opts.write(true).read(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
        let mut file = opts.open(path).map_err(|e| io(path, "cannot create", e))?;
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
        })
    }

    /// The log at `path`, every frame checked. A torn last frame is cut and
    /// its length returned; any other fault refuses the open.
    pub fn open(path: &Path) -> Result<(EventsLog, Verified), EventsError> {
        regular(path)?;
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| io(path, "cannot open", e))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|e| io(path, "cannot read", e))?;
        let v = verify(&bytes)?;
        if v.torn > 0 {
            file.set_len(v.whole)
                .and_then(|_| file.sync_all())
                .map_err(|e| io(path, "cannot cut the torn frame of", e))?;
        }
        file.seek(SeekFrom::End(0))
            .map_err(|e| io(path, "cannot seek", e))?;
        let log = EventsLog {
            path: path.to_path_buf(),
            file,
            head: v.head,
            next: v.events.len() as u64,
        };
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
        let event = RunEvent {
            seq: self.next,
            source,
            receipt,
            body,
        };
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
        self.file
            .write_all(&frame)
            .and_then(|_| self.file.sync_data())
            .map_err(|e| io(&self.path, "cannot append to", e))?;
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
                    principal: "stewart".into(),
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
    fn a_torn_append_is_cut_and_the_log_goes_on_from_its_last_whole_frame() {
        let p = dir().join("events.log");
        let sent = three(&p);
        let whole = std::fs::read(&p).unwrap();
        for cut in [1, 3, 4, 20, 60] {
            std::fs::write(&p, &whole[..whole.len() - cut]).unwrap();
            let (mut log, v) = EventsLog::open(&p).unwrap();
            assert_eq!(v.events, sent[..2]);
            assert!(v.torn > 0);
            assert_eq!(log.next_seq(), 2);
            let next = log
                .append(
                    EventSource::Coord,
                    d(9),
                    EventBody::CoordEntry {
                        entry: "close".into(),
                    },
                )
                .unwrap();
            assert_eq!(next.seq, 2);
            let v = verify(&std::fs::read(&p).unwrap()).unwrap();
            assert_eq!(v.events.len(), 3);
            assert_eq!(v.torn, 0);
        }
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
    }
}
