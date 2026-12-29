//! The read path: a library answer kept by digest in a record folder, and
//! what of it the short-term memory's commit takes.
//!
//! Provenance: written in this repository (2026-12-20, packet LIB-H; R22 card
//! `evidence/review/harness-r22.txt` section 11, A-1 and "hosted library":
//! "the answer is kept in the run folder by digest, so replay never needs
//! the network"). No source file is carried.
//!
//! # The pull record
//!
//! ```text
//! pull = "ompl" version:u16 (=1) library:digest query:str k:u32
//!        n:u32 (point:16 entry:digest receipt:digest source:str date:10 text:str
//!               m:u32 supersedes:16*m)*n
//!        s:u32 superseded:16*s
//! str  = len:u32 LE, UTF-8 bytes
//! ```
//!
//! Its SHA-256 is the pull's receipt digest. It is written once to
//! `DIR/pull-<hex>.bin`; a file of that name with other bytes is refused.
//! [`read_record`] checks the name against the bytes and every hit's source
//! and text against its entry, so a record edited after the pull is refused.
//!
//! # Into the short-term memory
//!
//! [`memory_entries`] makes one `om_memory::Entry` per hit: the summary is
//! the finding with its source and the date read, the receipt is the pull's
//! digest (the receipt that admitted it to this machine) and the sources are
//! the hit's entry identity and the hosted receipt that admitted it there.
//! This is the commit path `om-loop --memory` uses (`om_memory::Memory::commit`);
//! a later run recalls the entries from the same shard.

use crate::entry::{hex, identity_of, point, put_str, string, LibraryHit, PointId};
use crate::library::LibraryAnswer;
use om_harness::sha256;
use om_ir::digest::Digest32;
use om_ir::reader::Reader;
use om_ir::OmError;
use std::path::{Path, PathBuf};

const PULL_MAGIC: &[u8; 4] = b"ompl";
const PULL_VERSION: u16 = 1;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("om-hosted pull: {what} ({detail})"))
}

/// The canonical bytes of a pull. See the module docs.
pub fn encode(a: &LibraryAnswer) -> Vec<u8> {
    let mut o = Vec::new();
    o.extend_from_slice(PULL_MAGIC);
    o.extend_from_slice(&PULL_VERSION.to_le_bytes());
    o.extend_from_slice(&a.library.0);
    put_str(&mut o, &a.query);
    o.extend_from_slice(&a.k.to_le_bytes());
    o.extend_from_slice(&(a.hits.len() as u32).to_le_bytes());
    for h in &a.hits {
        o.extend_from_slice(&h.point.0);
        o.extend_from_slice(&h.entry.0);
        o.extend_from_slice(&h.receipt.0);
        put_str(&mut o, &h.source);
        o.extend_from_slice(h.date_read.as_bytes());
        put_str(&mut o, &h.text);
        o.extend_from_slice(&(h.supersedes.len() as u32).to_le_bytes());
        for p in &h.supersedes {
            o.extend_from_slice(&p.0);
        }
    }
    o.extend_from_slice(&(a.superseded.len() as u32).to_le_bytes());
    for p in &a.superseded {
        o.extend_from_slice(&p.0);
    }
    o
}

/// Reads [`encode`]'s bytes, checking every hit.
fn decode(bytes: &[u8]) -> Result<LibraryAnswer, OmError> {
    let mut r = Reader::new(bytes, 0, "om-hosted pull");
    if r.take(4, "magic")? != PULL_MAGIC {
        return Err(refuse("the bytes are not a pull record", "magic"));
    }
    let v = r.u16("version")?;
    if v != PULL_VERSION {
        return Err(refuse(
            "the pull record is of another version and is not read",
            format!("found_version={v}, supported_version={PULL_VERSION}"),
        ));
    }
    let library = r.digest("library")?;
    let query = string(&mut r, "query")?;
    let k = r.u32("k")?;
    let n = r.u32("hits")?;
    let mut hits = Vec::new();
    for _ in 0..n {
        let id = point(&mut r, "point")?;
        let entry = r.digest("entry")?;
        let receipt = r.digest("receipt")?;
        let source = string(&mut r, "source")?;
        let date_read = String::from_utf8(r.take(10, "date")?.to_vec())
            .map_err(|_| refuse("a date is not UTF-8", "field=date"))?;
        let text = string(&mut r, "text")?;
        let m = r.u32("supersedes")?;
        let mut supersedes = Vec::new();
        for _ in 0..m {
            supersedes.push(point(&mut r, "supersedes")?);
        }
        let computed = identity_of(&source, &text);
        if computed != entry || PointId::of(computed) != id || receipt == Digest32::ZERO {
            return Err(refuse(
                "a hit in the record does not hash to its entry and id, or has no receipt",
                format!("point={}", id.text()),
            ));
        }
        hits.push(LibraryHit {
            point: id,
            entry,
            source,
            date_read,
            receipt,
            text,
            supersedes,
        });
    }
    let gone = r.u32("superseded")?;
    let mut superseded = Vec::new();
    for _ in 0..gone {
        superseded.push(point(&mut r, "superseded")?);
    }
    r.finish("pull record")?;
    Ok(LibraryAnswer {
        library,
        query,
        k,
        hits,
        superseded,
    })
}

fn record_name(d: &Digest32) -> String {
    format!("pull-{}.bin", hex(d))
}

/// Keeps `answer` in `dir` by digest; answers the digest (the pull's
/// receipt) and the file.
pub fn record(dir: &Path, answer: &LibraryAnswer) -> Result<(Digest32, PathBuf), OmError> {
    let bytes = encode(answer);
    let d = sha256(&bytes);
    let path = dir.join(record_name(&d));
    crate::own::folder(dir)
        .and_then(|()| crate::own::keep_bytes(&path, &bytes))
        .map_err(|why| {
            refuse(
                "cannot keep a pull record",
                format!("path={}, {why}", path.display()),
            )
        })?;
    Ok((d, path))
}

/// Reads the record at `path`, checking its name against its bytes.
pub fn read_record(path: &Path) -> Result<(Digest32, LibraryAnswer), OmError> {
    let bytes = std::fs::read(path).map_err(|e| {
        refuse(
            "cannot read a pull record",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })?;
    let d = sha256(&bytes);
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if name != record_name(&d) {
        return Err(refuse(
            "a pull record's bytes do not hash to its name",
            format!("path={}, computed={}", path.display(), hex(&d)),
        ));
    }
    Ok((d, decode(&bytes)?))
}

/// The short-term memory entries of a pull whose receipt is `pull`.
pub fn memory_entries(
    answer: &LibraryAnswer,
    pull: Digest32,
) -> Result<Vec<om_memory::Entry>, OmError> {
    answer
        .hits
        .iter()
        .map(|h| {
            om_memory::Entry::new(
                format!("{}\n(source: {}, read {})", h.text, h.source, h.date_read),
                pull,
                vec![h.entry, h.receipt],
            )
        })
        .collect()
}

/// Commits a pull to the short-term memory: how many entries it has, and how
/// many of them the memory did not hold yet.
pub fn remember(
    memory: &mut om_memory::Memory,
    answer: &LibraryAnswer,
    pull: Digest32,
) -> Result<(usize, usize), OmError> {
    let entries = memory_entries(answer, pull)?;
    let mut new = 0;
    for e in &entries {
        new += usize::from(!memory.commit(e)?.already_present);
    }
    memory.flush()?;
    Ok((entries.len(), new))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entry::ResearchEntry;

    fn answer() -> LibraryAnswer {
        let e = ResearchEntry::new(
            "https://a.example/p",
            "2026-12-20",
            Digest32([5; 32]),
            "a finding",
            &[],
        )
        .unwrap();
        LibraryAnswer {
            library: Digest32([1; 32]),
            query: "finding".into(),
            k: 4,
            hits: vec![LibraryHit {
                point: e.point(),
                entry: e.identity(),
                source: e.source().into(),
                date_read: e.date_read().into(),
                receipt: e.receipt(),
                text: e.text().into(),
                supersedes: vec![PointId([2; 16])],
            }],
            superseded: vec![PointId([3; 16])],
        }
    }

    #[cfg(feature = "edge")]
    #[test]
    fn a_pull_counts_what_the_memory_did_not_hold() {
        let dir = std::env::temp_dir().join(format!("om-hosted-remember-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut memory = om_memory::open(&dir).unwrap();
        let mut a = answer();
        let pull = Digest32([7; 32]);
        assert_eq!(remember(&mut memory, &a, pull).unwrap(), (1, 1));
        let more = |text: &str| LibraryHit {
            text: text.into(),
            ..a.hits[0].clone()
        };
        a.hits = vec![more("a finding"), more("a second"), more("a third")];
        assert_eq!(remember(&mut memory, &a, pull).unwrap(), (3, 2));
        assert_eq!(remember(&mut memory, &a, pull).unwrap(), (3, 0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_pull_is_kept_by_digest_and_read_back() {
        let dir = std::env::temp_dir().join(format!("om-hosted-pull-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let a = answer();
        let (d, path) = record(&dir, &a).unwrap();
        assert_eq!(
            record(&dir, &a).unwrap().0,
            d,
            "a second record of the same pull is the same file"
        );
        let (d2, back) = read_record(&path).unwrap();
        assert_eq!((d2, back), (d, a.clone()));
        let entries = memory_entries(&a, d).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].receipt(), d);
        assert!(entries[0].sources().contains(&a.hits[0].entry));
        // It is the owner's alone, and one cut short by a crash is written anew.
        let mode = std::os::unix::fs::MetadataExt::mode(&path.metadata().unwrap());
        assert_eq!(mode & 0o777, 0o600);
        let mut bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..20]).unwrap();
        record(&dir, &a).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        // A record changed on disk is refused.
        let at = bytes.len() - 30;
        bytes[at] ^= 1;
        std::fs::write(&path, &bytes).unwrap();
        assert!(read_record(&path)
            .unwrap_err()
            .to_string()
            .contains("do not hash"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_changed_hit_or_version_is_refused() {
        let a = answer();
        let mut b = encode(&a);
        let i = b.windows(9).position(|w| w == b"a finding").unwrap();
        b[i] = b'A';
        assert!(decode(&b)
            .unwrap_err()
            .to_string()
            .contains("does not hash"));
        let mut c = encode(&a);
        c[4] = 0;
        assert!(decode(&c)
            .unwrap_err()
            .to_string()
            .contains("found_version=0"));
    }
}
