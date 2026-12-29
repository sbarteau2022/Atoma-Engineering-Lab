//! The frontier log: chained entries on disk, the only state of a goal
//! (C99 a), and the blob store beside it.
//!
//! Provenance: written in this repository for packet PH-3, in the form of the
//! agent loop's log (`om-harness` `agent/log.rs`): a frame is a body and the
//! SHA-256 of the body, and a body names the digest of the entry before it.
//!
//! ```text
//! log   = "om-frontier-log" (15 bytes)  version:u16 (=1)  frame*
//! frame = body_len:u32 (<= 1 MiB)  body  digest:32
//! body  = prev:32  seq:u64  event   (event: `Event::encode`)
//! ```
//!
//! `frontier-loop/HEAD` holds the hex of the last entry's digest and is
//! replaced (temporary file, rename) after each entry is appended and synced.
//! A log may hold one more frame than `HEAD` names: an entry whose append
//! finished and whose `HEAD` write did not. Opening drops that frame (the step
//! is redone and, the ports being the same, mints the same bytes). A frame cut
//! short and any other difference from `HEAD` are refusals: the chain detects an edit, a
//! truncation or a reordering relative to the head, and nothing more (no
//! secret key; the same limit as the harness's receipts).
//!
//! A missing log is a goal not opened. A corrupt log is a refusal, never "no
//! goal" (C99: the Python read a corrupt file as an empty state).

use crate::codec::{hex, refuse, sha, Enc};
use crate::types::Event;
use om_ir::digest::{unhex, Digest32};
use om_ir::OmError;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

pub const LOG_MAGIC: &[u8; 15] = b"om-frontier-log";
pub const LOG_VERSION: u16 = 1;
pub const MAX_BODY: usize = 1 << 20;

/// One verified entry.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub seq: u64,
    pub prev: Digest32,
    pub event: Event,
    pub digest: Digest32,
}

fn body_of(prev: &Digest32, seq: u64, event: &Event) -> Vec<u8> {
    let mut e = Enc::default();
    e.digest(prev);
    e.u64(seq);
    e.0.extend_from_slice(&event.encode());
    e.0
}

/// The log of one goal, held in memory and appended to its file.
#[derive(Debug)]
pub struct FrontierLog {
    dir: PathBuf,
    entries: Vec<Entry>,
}

fn parse_hex(s: &str) -> Option<Digest32> {
    unhex(s.trim()).map(Digest32)
}

/// Decode a log's bytes, verifying every frame and the chain. Returns all
/// frames; the caller decides which head is the right one.
pub fn decode_frames(bytes: &[u8]) -> Result<Vec<Entry>, OmError> {
    if bytes.len() < 17 || &bytes[..15] != LOG_MAGIC {
        return Err(refuse("not a frontier log", "magic"));
    }
    let version = u16::from_le_bytes([bytes[15], bytes[16]]);
    if version != LOG_VERSION {
        return Err(refuse(
            "frontier log version not read by this build",
            format!("version={version}"),
        ));
    }
    let mut at = 17usize;
    let mut out: Vec<Entry> = Vec::new();
    let mut prev = Digest32([0u8; 32]);
    while at < bytes.len() {
        if bytes.len() - at < 4 {
            return Err(refuse("a frame is cut in its length", format!("at={at}")));
        }
        let n =
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize;
        at += 4;
        if n > MAX_BODY || bytes.len() - at < n + 32 {
            return Err(refuse(
                "a frame is cut or too long",
                format!("at={at}, len={n}"),
            ));
        }
        let body = &bytes[at..at + n];
        let mut dg = [0u8; 32];
        dg.copy_from_slice(&bytes[at + n..at + n + 32]);
        at += n + 32;
        let digest = Digest32(dg);
        if sha(body) != digest {
            return Err(refuse(
                "a frame's digest is not the SHA-256 of its body",
                format!("seq={}", out.len()),
            ));
        }
        if body.len() < 40 {
            return Err(refuse(
                "a frame body is shorter than its header",
                format!("seq={}", out.len()),
            ));
        }
        let mut p = [0u8; 32];
        p.copy_from_slice(&body[..32]);
        let seq = u64::from_le_bytes(body[32..40].try_into().unwrap_or([0; 8]));
        if Digest32(p) != prev || seq != out.len() as u64 {
            return Err(refuse(
                "the chain is broken",
                format!("seq={seq}, want={}", out.len()),
            ));
        }
        let event = Event::decode(&body[40..])?;
        if seq == 0 && !matches!(event, Event::Open { .. }) {
            return Err(refuse("the first entry is not Open", "seq=0"));
        }
        if seq > 0 && matches!(event, Event::Open { .. }) {
            return Err(refuse("a second Open", format!("seq={seq}")));
        }
        prev = digest;
        out.push(Entry {
            seq,
            prev: Digest32(p),
            event,
            digest,
        });
    }
    Ok(out)
}

/// Whether `bytes` are no more than the start of a log: its head and at most
/// one frame, whole or cut.
fn never_begun(bytes: &[u8]) -> bool {
    let head = LOG_MAGIC.len() + 2;
    let magic = bytes.len().min(LOG_MAGIC.len());
    let first = bytes.get(head..head + 4).map_or(bytes.len(), |n| {
        let mut len = [0; 4];
        len.copy_from_slice(n);
        head + 4 + u32::from_le_bytes(len) as usize + 32
    });
    bytes[..magic] == LOG_MAGIC[..magic] && bytes.len() <= first
}

impl FrontierLog {
    pub fn log_path(dir: &Path) -> PathBuf {
        dir.join("log.bin")
    }
    pub fn head_path(dir: &Path) -> PathBuf {
        dir.join("HEAD")
    }

    /// Open the log of `dir` (a `frontier-loop` folder). `Ok(None)` when no
    /// log exists. Refuses a log that does not end at `HEAD` or one frame
    /// after it.
    pub fn open(dir: &Path) -> Result<Option<FrontierLog>, OmError> {
        let lp = Self::log_path(dir);
        if !lp.exists() {
            return Ok(None);
        }
        let bytes = fs::read(&lp).map_err(|e| refuse("cannot read the log", e))?;
        // `HEAD` is written after the first frame is synced, so a log without
        // it that holds no second frame was never begun: it is made again.
        if !Self::head_path(dir).exists() && never_begun(&bytes) {
            fs::remove_file(&lp).map_err(|e| refuse("cannot remove a log never begun", e))?;
            return Ok(None);
        }
        let mut frames = decode_frames(&bytes)?;
        let head_text =
            fs::read_to_string(Self::head_path(dir)).map_err(|e| refuse("cannot read HEAD", e))?;
        let head = parse_hex(&head_text)
            .ok_or_else(|| refuse("HEAD is not 64 lowercase hex digits", head_text.trim()))?;
        let last = frames.last().map(|e| e.digest);
        if last != Some(head) {
            let before = if frames.len() >= 2 {
                Some(frames[frames.len() - 2].digest)
            } else {
                None
            };
            if before == Some(head) {
                frames.pop();
                let mut keep = Vec::from(&LOG_MAGIC[..]);
                keep.extend_from_slice(&LOG_VERSION.to_le_bytes());
                for f in &frames {
                    let body = body_of(&f.prev, f.seq, &f.event);
                    keep.extend_from_slice(&(body.len() as u32).to_le_bytes());
                    keep.extend_from_slice(&body);
                    keep.extend_from_slice(&f.digest.0);
                }
                write_replace(&lp, &keep, None)?;
            } else {
                return Err(refuse(
                    "the log does not end at HEAD",
                    format!("head={}", hex(&head)),
                ));
            }
        }
        Ok(Some(FrontierLog {
            dir: dir.to_path_buf(),
            entries: frames,
        }))
    }

    /// Create a new log in `dir` with its `Open` entry. Refuses when a log
    /// exists.
    pub fn create(dir: &Path, open: Event) -> Result<FrontierLog, OmError> {
        if !matches!(open, Event::Open { .. }) {
            return Err(refuse("a log starts with Open", "create"));
        }
        fs::create_dir_all(dir).map_err(|e| refuse("cannot create the loop folder", e))?;
        let lp = Self::log_path(dir);
        if lp.exists() {
            return Err(refuse("a frontier log already exists", lp.display()));
        }
        let mut head = Vec::from(&LOG_MAGIC[..]);
        head.extend_from_slice(&LOG_VERSION.to_le_bytes());
        fs::write(&lp, head).map_err(|e| refuse("cannot write the log", e))?;
        let mut log = FrontierLog {
            dir: dir.to_path_buf(),
            entries: Vec::new(),
        };
        log.append(open)?;
        Ok(log)
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn head(&self) -> Digest32 {
        self.entries
            .last()
            .map(|e| e.digest)
            .unwrap_or(Digest32([0u8; 32]))
    }

    /// Append one event: frame, sync, then `HEAD`.
    pub fn append(&mut self, event: Event) -> Result<Digest32, OmError> {
        if let Some(Entry {
            event: Event::Close { .. },
            ..
        }) = self.entries.last()
        {
            return Err(refuse("the log is closed", "append after Close"));
        }
        let seq = self.entries.len() as u64;
        let prev = self.head();
        let body = body_of(&prev, seq, &event);
        if body.len() > MAX_BODY {
            return Err(refuse(
                "an entry is over 1 MiB",
                format!("len={}", body.len()),
            ));
        }
        let digest = sha(&body);
        let mut f = OpenOptions::new()
            .append(true)
            .open(Self::log_path(&self.dir))
            .map_err(|e| refuse("cannot append to the log", e))?;
        let mut frame = Vec::with_capacity(body.len() + 36);
        frame.extend_from_slice(&(body.len() as u32).to_le_bytes());
        frame.extend_from_slice(&body);
        frame.extend_from_slice(&digest.0);
        f.write_all(&frame)
            .map_err(|e| refuse("cannot append to the log", e))?;
        f.sync_all().map_err(|e| refuse("cannot sync the log", e))?;
        write_replace(
            &Self::head_path(&self.dir),
            format!("{}\n", hex(&digest)).as_bytes(),
            None,
        )?;
        self.entries.push(Entry {
            seq,
            prev,
            event,
            digest,
        });
        Ok(digest)
    }

    /// The log file's bytes.
    pub fn bytes(&self) -> Result<Vec<u8>, OmError> {
        fs::read(Self::log_path(&self.dir)).map_err(|e| refuse("cannot read the log", e))
    }
}

/// Put `bytes` at `path` through a file beside it, so that `path` holds the old
/// bytes or the new ones. With `mode`, the file has it from before its first
/// byte is readable.
pub(crate) fn write_replace(path: &Path, bytes: &[u8], mode: Option<u32>) -> Result<(), OmError> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".om-frontier-tmp");
    let tmp = PathBuf::from(tmp);
    {
        let mut f = fs::File::create(&tmp)
            .map_err(|e| refuse("cannot write a file", format!("{}: {e}", tmp.display())))?;
        if let Some(mode) = mode {
            f.set_permissions(fs::Permissions::from_mode(mode))
                .map_err(|e| refuse("cannot write a file", e))?;
        }
        f.write_all(bytes)
            .map_err(|e| refuse("cannot write a file", e))?;
        f.sync_all().map_err(|e| refuse("cannot sync a file", e))?;
    }
    fs::rename(&tmp, path)
        .map_err(|e| refuse("cannot replace a file", format!("{}: {e}", path.display())))
}

/// Text and bytes the log names by digest: documents, reasons, snapshots.
#[derive(Debug, Clone)]
pub struct Blobs {
    dir: PathBuf,
}

impl Blobs {
    pub fn open(loop_dir: &Path) -> Result<Blobs, OmError> {
        let dir = loop_dir.join("blobs");
        // Blobs hold bytes of the target's files, private ones included.
        fs::create_dir_all(&dir)
            .and_then(|()| fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)))
            .map_err(|e| refuse("cannot create the blob folder", e))?;
        Ok(Blobs { dir })
    }

    pub fn put(&self, bytes: &[u8]) -> Result<Digest32, OmError> {
        let d = sha(bytes);
        let p = self.dir.join(hex(&d));
        if !p.exists() {
            write_replace(&p, bytes, None)?;
        }
        Ok(d)
    }

    /// The bytes under `d`, checked against `d`.
    pub fn get(&self, d: &Digest32) -> Result<Vec<u8>, OmError> {
        let b = fs::read(self.dir.join(hex(d)))
            .map_err(|e| refuse("a blob is missing", format!("{}: {e}", hex(d))))?;
        if sha(&b) != *d {
            return Err(refuse("a blob's bytes are not its digest", hex(d)));
        }
        Ok(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::EntryReason;

    fn dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("om-frontier-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn open() -> Event {
        Event::Open {
            goal: Digest32::ZERO,
            entry: EntryReason::Owner,
            max_rounds: 1,
            max_tokens: 0,
            max_millis: 0,
            skills: Vec::new(),
        }
    }

    fn end(round: u32) -> Event {
        Event::CycleEnd { round, strikes: 0 }
    }

    /// The bytes of a log of these bodies, each framed with its own digest.
    fn framed(bodies: &[Vec<u8>]) -> Vec<u8> {
        let mut out = LOG_MAGIC.to_vec();
        out.extend_from_slice(&LOG_VERSION.to_le_bytes());
        for b in bodies {
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
            out.extend_from_slice(&sha(b).0);
        }
        out
    }

    #[test]
    fn frames_are_read_whole_chained_and_opened_once() {
        let first = body_of(&Digest32::ZERO, 0, &open());
        let after = sha(&first);
        let good = framed(&[first.clone(), body_of(&after, 1, &end(1))]);
        assert_eq!(decode_frames(&good).unwrap().len(), 2);
        assert_eq!(decode_frames(&framed(&[])).unwrap().len(), 0);
        let says = |bytes: &[u8], want: &str| {
            let e = format!("{:?}", decode_frames(bytes).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        };
        says(&framed(&[])[..16], "magic");
        let mut other = framed(&[]);
        other[0] ^= 1;
        says(&other, "magic");
        let one = framed(std::slice::from_ref(&first));
        says(&[&one[..], &[0, 0, 0]].concat(), "cut in its length");
        says(&[&one[..], &[0, 0, 0, 0]].concat(), "cut or too long");
        says(&one[..one.len() - 1], "cut or too long");
        let mut flipped = one.clone();
        *flipped.last_mut().unwrap() ^= 1;
        says(&flipped, "SHA-256");
        says(&framed(&[vec![0; 39]]), "shorter");
        // Forty bytes are a whole header, refused for what follows it.
        let e = format!("{:?}", decode_frames(&framed(&[vec![0; 40]])).unwrap_err());
        assert!(!e.contains("shorter"), "{e}");
        says(
            &framed(&[first.clone(), body_of(&after, 2, &end(1))]),
            "chain",
        );
        says(
            &framed(&[first.clone(), body_of(&Digest32::ZERO, 1, &end(1))]),
            "chain",
        );
        says(&framed(&[body_of(&Digest32::ZERO, 0, &end(1))]), "not Open");
        says(
            &framed(&[first, body_of(&after, 1, &open())]),
            "second Open",
        );
        // A frame of the longest body is judged by what it holds, not by its length.
        let mut longest = vec![0; MAX_BODY];
        longest[32..40].copy_from_slice(&7u64.to_le_bytes());
        says(&framed(&[longest]), "chain");
        says(&framed(&[vec![0; MAX_BODY + 1]]), "cut or too long");
    }

    #[test]
    fn a_log_not_past_its_first_frame_was_never_begun() {
        let one = framed(&[body_of(&Digest32::ZERO, 0, &open())]);
        for n in 0..=one.len() {
            assert!(never_begun(&one[..n]), "{n} of {}", one.len());
        }
        assert!(!never_begun(&[&one[..], &[0]].concat()));
        assert!(!never_begun(b"not"));
        // A head and a cut length is the start of a log; more is not.
        let mut long = framed(&[]);
        long.extend_from_slice(&[1, 2, 3, 4]);
        assert!(never_begun(&long));
    }

    #[test]
    fn head_names_the_last_frame_or_the_one_before() {
        let d = dir("head");
        let mut log = FrontierLog::create(&d, open()).unwrap();
        let mut heads = vec![log.head()];
        for round in 1..5 {
            heads.push(log.append(end(round)).unwrap());
        }
        assert_eq!(log.entries().len(), 5);
        assert_eq!(log.bytes().unwrap(), fs::read(d.join("log.bin")).unwrap());
        let head = |h: &Digest32| fs::write(d.join("HEAD"), hex(h)).unwrap();
        head(&heads[2]);
        assert!(FrontierLog::open(&d).is_err());
        head(&heads[3]);
        assert_eq!(FrontierLog::open(&d).unwrap().unwrap().entries().len(), 4);
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn an_entry_of_one_mebibyte_is_the_longest() {
        let d = dir("long");
        let mut log = FrontierLog::create(&d, open()).unwrap();
        let entry = |n: usize| Event::MergeIntent {
            round: 1,
            order: vec![0; n],
            snapshot: Digest32::ZERO,
            usage: Default::default(),
        };
        let fixed = body_of(&Digest32::ZERO, 1, &entry(0)).len();
        assert!(log.append(entry(MAX_BODY - fixed + 1)).is_err());
        log.append(entry(MAX_BODY - fixed)).unwrap();
        assert_eq!(FrontierLog::open(&d).unwrap().unwrap().entries().len(), 2);
        fs::remove_dir_all(&d).unwrap();
    }
    use super::parse_hex;

    #[test]
    fn a_digest_of_64_bytes_that_is_not_ascii_is_refused_and_does_not_panic() {
        assert!(parse_hex(&format!("a\u{e9}{}", "0".repeat(61))).is_none());
        assert_eq!(parse_hex(&"0".repeat(64)).map(|d| d.0), Some([0; 32]));
    }

    #[test]
    fn a_head_in_upper_case_is_refused() {
        assert_eq!(parse_hex(&"AB".repeat(32)), None);
        assert_eq!(
            parse_hex(&format!("{}\n", "ab".repeat(32))).map(|d| d.0),
            Some([0xab; 32])
        );
    }
}
