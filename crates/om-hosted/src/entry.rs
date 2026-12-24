//! A research library entry: what may be written to the hosted library, how
//! it is named, and how a point read back is checked.
//!
//! Provenance: written in this repository (2026-12-20) for the write rules of
//! the R22 card `evidence/review/harness-r22.txt` section 14a. No source file
//! is carried.
//!
//! # What an entry is (14a, binding)
//!
//! Research from a public source and nothing else: the source's `https://`
//! address, the date it was read, the digest of the receipt of the pull that
//! found it, and the finding's text. The type has no field for code, a
//! prompt, a reply, a path or a run record, and [`ResearchEntry::new`]
//! refuses a text that the screen below catches. The screen is a floor, not
//! a proof: it catches absolute paths, private key blocks, secret-shaped
//! tokens and any value the caller names as secret (the keys in play); it
//! cannot tell the owner's prose from a paper's. That the text is research
//! is the orchestrator's claim, receipted by the pull digest.
//!
//! # Names
//!
//! - `identity`: SHA-256 over `om-hosted-library-entry-v1`, 0x00, then the
//!   source and the text, each as u32 little-endian length and bytes. The
//!   same finding from the same source is one entry whenever and by whichever
//!   pull it was found, so it is never submitted twice.
//! - `point`: the hosted point id, a UUID from the identity's first 16 bytes
//!   (version nibble 8, RFC 9562 variant bits). The hosted library's id is a
//!   function of the content, so checking "already there" is one lookup.
//! - `content digest`: SHA-256 of [`ResearchEntry::encode`], every field.
//!
//! # The payload of a point
//!
//! `{"schema":1,"entry":HEX,"source":URL,"date_read":DATE,"receipt":HEX,
//! "text":TEXT,"supersedes":[UUID,..]}` and the text again as the BM25
//! document of the sparse vector. [`check_payload`] refuses a point whose
//! schema is another, whose receipt is missing or zero, or whose source and
//! text no longer hash to its `entry` and its id (a changed summary).

use om_harness::sha256;
use om_ir::digest::{unhex, Digest32};
use om_ir::OmError;

/// The payload schema this build writes and reads.
pub const PAYLOAD_SCHEMA: i64 = 1;
/// The longest text of an entry.
pub const MAX_TEXT_BYTES: usize = 16 * 1024;
/// The longest source address.
pub const MAX_SOURCE_BYTES: usize = 2048;
/// First bytes of [`ResearchEntry::encode`].
pub const ENTRY_MAGIC: &[u8; 4] = b"omle";
/// Version of [`ResearchEntry::encode`].
pub const ENTRY_VERSION: u16 = 1;
const IDENTITY_SCHEME: &[u8] = b"om-hosted-library-entry-v1";

fn invalid(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Invalid(format!("om-hosted entry: {what} ({detail})"))
}

/// A research finding from a public source, admitted by a pull's receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResearchEntry {
    source: String,
    date_read: String,
    receipt: Digest32,
    text: String,
}

/// A hosted point id (a UUID's 16 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PointId(pub [u8; 16]);

impl PointId {
    /// From an identity digest: its first 16 bytes with the UUID version 8
    /// and variant bits set.
    pub fn of(identity: Digest32) -> PointId {
        let mut b = [0u8; 16];
        b.copy_from_slice(&identity.0[..16]);
        b[6] = (b[6] & 0x0f) | 0x80;
        b[8] = (b[8] & 0x3f) | 0x80;
        PointId(b)
    }

    /// The hyphenated lower-case form the REST API takes.
    pub fn text(&self) -> String {
        let h = om_ir::digest::hex(&self.0);
        format!(
            "{}-{}-{}-{}-{}",
            &h[0..8],
            &h[8..12],
            &h[12..16],
            &h[16..20],
            &h[20..32]
        )
    }

    /// Parses the hyphenated form (any case).
    pub fn parse(text: &str) -> Option<PointId> {
        let text = text.to_ascii_lowercase();
        let hex: String = text.chars().filter(|c| *c != '-').collect();
        let p = PointId(unhex(&hex)?);
        (p.text() == text).then_some(p)
    }
}

/// Lower-case hex of a digest.
pub fn hex(d: &Digest32) -> String {
    d.to_string()
}

/// Parses 64 lowercase hex characters.
pub fn parse_hex(text: &str) -> Option<Digest32> {
    unhex(text).map(Digest32)
}

/// The identity of a (source, text) pair.
pub fn identity_of(source: &str, text: &str) -> Digest32 {
    let mut b = Vec::with_capacity(IDENTITY_SCHEME.len() + 9 + source.len() + text.len());
    b.extend_from_slice(IDENTITY_SCHEME);
    b.push(0);
    put_str(&mut b, source);
    put_str(&mut b, text);
    sha256(&b)
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Checks a source address: `https://` to a named public host.
pub fn check_source(source: &str) -> Result<(), OmError> {
    if source.len() > MAX_SOURCE_BYTES {
        return Err(invalid(
            "the source address is too long",
            format!("bytes={}, limit={MAX_SOURCE_BYTES}", source.len()),
        ));
    }
    let Some(rest) = source.strip_prefix("https://") else {
        return Err(invalid(
            "a source is a public https:// address; a path, a file or a plain http:// address is not a public source",
            format!("bytes={}", source.len()),
        ));
    };
    if !source.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(invalid(
            "a source address holds a space, a control byte or a byte outside ASCII",
            format!("bytes={}", source.len()),
        ));
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.contains('@') {
        return Err(invalid(
            "a source address holds user information",
            "rule=public",
        ));
    }
    let host = authority
        .rsplit_once(':')
        .map_or(authority, |(h, _)| h)
        .trim_start_matches('[')
        .trim_end_matches(']');
    if host.parse::<std::net::IpAddr>().is_ok()
        || !host.contains('.')
        || host.eq_ignore_ascii_case("localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || host.ends_with(".localhost")
    {
        return Err(invalid(
            "a source's host is an address, a single label or a local name; a public source has a public name",
            "rule=public",
        ));
    }
    Ok(())
}

/// Checks a date: `YYYY-MM-DD`, a real calendar day from 2000.
pub fn check_date(date: &str) -> Result<(), OmError> {
    let b = date.as_bytes();
    let ok = b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit());
    if !ok {
        return Err(invalid(
            "the date read is not YYYY-MM-DD",
            format!("bytes={}", b.len()),
        ));
    }
    let y: u32 = date[0..4].parse().unwrap_or(0);
    let m: u32 = date[5..7].parse().unwrap_or(0);
    let d: u32 = date[8..10].parse().unwrap_or(0);
    let leap = (y.is_multiple_of(4) && !y.is_multiple_of(100)) || y.is_multiple_of(400);
    let days = match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => 0,
    };
    if y < 2000 || d == 0 || d > days {
        return Err(invalid(
            "the date read is not a calendar day from 2000",
            format!("date={date}"),
        ));
    }
    Ok(())
}

/// The screen of 14a's "never the owner's code, prompts, replies, paths or
/// run records" that a text can be checked by. Each rule is named in the
/// refusal; the matched bytes are not.
pub fn screen_text(text: &str, secrets: &[&str]) -> Result<(), OmError> {
    if text.trim().is_empty() {
        return Err(invalid("the text is empty", "bytes=0"));
    }
    if text.len() > MAX_TEXT_BYTES {
        return Err(invalid(
            "the text is longer than the limit",
            format!("bytes={}, limit={MAX_TEXT_BYTES}", text.len()),
        ));
    }
    for s in secrets {
        if !s.is_empty() && text.contains(s) {
            return Err(invalid("the text holds a key value in play", "rule=secret"));
        }
    }
    for marker in ["-----BEGIN", "PRIVATE KEY"] {
        if text.contains(marker) {
            return Err(invalid("the text holds a key block", "rule=key_block"));
        }
    }
    for marker in [
        "/home/", "/Users/", "/root/", "/tmp/", "/var/", "/etc/", "~/", ":\\", "file://",
    ] {
        if text.contains(marker) {
            return Err(invalid(
                "the text holds what reads as a local path",
                "rule=path",
            ));
        }
    }
    // A run of 24 or more token characters that mixes letters and digits
    // reads as a key or a token, not as research prose. A 64-character
    // lower-case hex digest is let through: a research entry may cite one.
    for word in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-')) {
        if word.len() < 24 {
            continue;
        }
        let digits = word.bytes().any(|b| b.is_ascii_digit());
        let letters = word.bytes().any(|b| b.is_ascii_alphabetic());
        let hex_digest = word.len() == 64
            && word
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase());
        if digits && letters && !hex_digest {
            return Err(invalid(
                "the text holds a token-shaped word (letters and digits, 24 or more characters)",
                "rule=token",
            ));
        }
    }
    Ok(())
}

impl ResearchEntry {
    /// An entry, or the reason it is refused. `secrets` are the key values in
    /// play; the text may not contain any of them.
    pub fn new(
        source: &str,
        date_read: &str,
        receipt: Digest32,
        text: &str,
        secrets: &[&str],
    ) -> Result<ResearchEntry, OmError> {
        check_source(source)?;
        check_date(date_read)?;
        if receipt == Digest32::ZERO {
            return Err(invalid(
                "no receipt digest; an entry is admitted by the receipt of the pull that found it",
                "receipt=zero",
            ));
        }
        screen_text(text, secrets)?;
        Ok(ResearchEntry {
            source: source.to_string(),
            date_read: date_read.to_string(),
            receipt,
            text: text.to_string(),
        })
    }

    pub fn source(&self) -> &str {
        &self.source
    }
    pub fn date_read(&self) -> &str {
        &self.date_read
    }
    pub fn receipt(&self) -> Digest32 {
        self.receipt
    }
    pub fn text(&self) -> &str {
        &self.text
    }

    /// See the module docs.
    pub fn identity(&self) -> Digest32 {
        identity_of(&self.source, &self.text)
    }

    pub fn point(&self) -> PointId {
        PointId::of(self.identity())
    }

    /// The canonical bytes: magic, version (u16 LE), source, date (10
    /// bytes), receipt (32 bytes), text; strings as u32 LE length and bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(ENTRY_MAGIC);
        out.extend_from_slice(&ENTRY_VERSION.to_le_bytes());
        put_str(&mut out, &self.source);
        out.extend_from_slice(self.date_read.as_bytes());
        out.extend_from_slice(&self.receipt.0);
        put_str(&mut out, &self.text);
        out
    }

    pub fn content_digest(&self) -> Digest32 {
        sha256(&self.encode())
    }

    /// Reads [`Self::encode`]'s bytes, checking the entry again (with no key
    /// values: they were checked when it was made).
    pub fn decode(bytes: &[u8]) -> Result<ResearchEntry, OmError> {
        let mut r = Reader { b: bytes, at: 0 };
        if r.take(4)? != ENTRY_MAGIC {
            return Err(invalid("the bytes are not an entry", "magic"));
        }
        let v = u16::from_le_bytes(r.take(2)?.try_into().unwrap_or_default());
        if v != ENTRY_VERSION {
            return Err(invalid(
                "the entry is of another version and is not read",
                format!("found_version={v}, supported_version={ENTRY_VERSION}"),
            ));
        }
        let source = r.string()?;
        let date = std::str::from_utf8(r.take(10)?)
            .map_err(|_| invalid("the date is not UTF-8", "field=date"))?
            .to_string();
        let mut receipt = [0u8; 32];
        receipt.copy_from_slice(r.take(32)?);
        let text = r.string()?;
        if r.at != bytes.len() {
            return Err(invalid("bytes after the entry", format!("at={}", r.at)));
        }
        ResearchEntry::new(&source, &date, Digest32(receipt), &text, &[])
    }
}

pub(crate) struct Reader<'a> {
    pub b: &'a [u8],
    pub at: usize,
}

impl<'a> Reader<'a> {
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], OmError> {
        let end = self
            .at
            .checked_add(n)
            .filter(|e| *e <= self.b.len())
            .ok_or_else(|| invalid("the bytes end early", format!("at={}, need={n}", self.at)))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    pub fn u32(&mut self) -> Result<u32, OmError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().unwrap_or_default(),
        ))
    }
    pub fn string(&mut self) -> Result<String, OmError> {
        let n = self.u32()? as usize;
        String::from_utf8(self.take(n)?.to_vec())
            .map_err(|_| invalid("a string is not UTF-8", format!("at={}", self.at)))
    }
}

/// A point read back from the hosted library, checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryHit {
    pub point: PointId,
    /// The identity its source and text hash to (checked).
    pub entry: Digest32,
    pub source: String,
    pub date_read: String,
    /// The receipt of the pull that admitted it (never zero).
    pub receipt: Digest32,
    pub text: String,
    /// The points this one supersedes.
    pub supersedes: Vec<PointId>,
}

/// Checks a point's id and payload (a parsed JSON object) and gives the hit.
/// See the module docs for what is refused.
pub fn check_payload(point: &str, payload: &om_json::Node) -> Result<LibraryHit, OmError> {
    let refuse = |what: &str, detail: String| {
        OmError::Refused(format!(
            "om-hosted library: {what} (point={point}, {detail})"
        ))
    };
    let Some(id) = PointId::parse(point) else {
        return Err(refuse("a point id is not a UUID", "field=id".to_string()));
    };
    if !payload.is_object() {
        return Err(refuse(
            "a point has no payload object",
            "field=payload".to_string(),
        ));
    }
    let string = |key: &str| {
        payload
            .get(key)
            .and_then(|m| m.value.as_str().map(str::to_string))
    };
    match payload.get("schema").and_then(|m| m.value.as_i64()) {
        Some(PAYLOAD_SCHEMA) => {}
        Some(other) => {
            return Err(refuse(
                "a point's payload is of another schema and is not read",
                format!("found_schema={other}, supported_schema={PAYLOAD_SCHEMA}"),
            ))
        }
        None => {
            return Err(refuse(
                "a point's payload has no schema: it was not written by this client",
                format!("supported_schema={PAYLOAD_SCHEMA}"),
            ))
        }
    }
    let digest = |k: &str| match string(k) {
        Some(h) => parse_hex(&h).map(Some).ok_or_else(|| {
            refuse(
                "a point's digest is not 64 lowercase hex characters",
                format!("field={k}"),
            )
        }),
        None => Ok(None),
    };
    let Some(receipt) = digest("receipt")?.filter(|r| *r != Digest32::ZERO) else {
        return Err(refuse(
            "a point has no receipt: nothing enters the library without the receipt of the pull that found it",
            "field=receipt".to_string(),
        ));
    };
    let (Some(source), Some(text), Some(date_read)) =
        (string("source"), string("text"), string("date_read"))
    else {
        return Err(refuse(
            "a point's payload lacks its source, text or date",
            "fields=source,text,date_read".to_string(),
        ));
    };
    let entry = digest("entry")?;
    let computed = identity_of(&source, &text);
    if entry != Some(computed) || PointId::of(computed) != id {
        return Err(refuse(
            "a point's source or text no longer hashes to its entry and id: it changed after admission",
            format!("computed={}", hex(&computed)),
        ));
    }
    let mut supersedes = Vec::new();
    if let Some(m) = payload.get("supersedes") {
        let Some(items) = m.value.as_array() else {
            return Err(refuse(
                "`supersedes` is not an array",
                "field=supersedes".to_string(),
            ));
        };
        for item in items {
            let p = item.as_str().and_then(PointId::parse).ok_or_else(|| {
                refuse(
                    "`supersedes` holds something other than a point id",
                    "field=supersedes".to_string(),
                )
            })?;
            supersedes.push(p);
        }
    }
    Ok(LibraryHit {
        point: id,
        entry: computed,
        source,
        date_read,
        receipt,
        text,
        supersedes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: Digest32 = Digest32([7; 32]);

    fn entry(text: &str) -> Result<ResearchEntry, OmError> {
        ResearchEntry::new(
            "https://qdrant.tech/documentation/",
            "2026-12-20",
            R,
            text,
            &["sk-key-in-play"],
        )
    }

    #[test]
    fn an_entry_round_trips_and_names_itself_by_content() {
        let e = entry("BM25 needs no embedding model.").unwrap();
        let back = ResearchEntry::decode(&e.encode()).unwrap();
        assert_eq!(back, e);
        let later = ResearchEntry::new(
            "https://qdrant.tech/documentation/",
            "2026-12-21",
            Digest32([9; 32]),
            "BM25 needs no embedding model.",
            &[],
        )
        .unwrap();
        // Read again on another day by another pull: the same entry.
        assert_eq!(later.point(), e.point());
        assert_ne!(later.content_digest(), e.content_digest());
        let p = e.point();
        assert_eq!(PointId::parse(&p.text()), Some(p));
        assert_eq!(p.text().as_bytes()[14], b'8');
    }

    #[test]
    fn a_digest_in_upper_case_is_refused() {
        assert_eq!(parse_hex(&"ab".repeat(32)), Some(Digest32([0xab; 32])));
        assert_eq!(parse_hex(&"AB".repeat(32)), None);
    }

    #[test]
    fn a_point_id_is_read_in_any_case_and_one_that_is_not_ascii_does_not_panic() {
        let text = "abababab-abab-abab-abab-abababababab";
        assert_eq!(PointId::parse(text), Some(PointId([0xab; 16])));
        assert_eq!(
            PointId::parse(&text.to_uppercase()),
            Some(PointId([0xab; 16]))
        );
        assert_eq!(PointId::parse(&"ab".repeat(16)), None);
        assert_eq!(PointId::parse(&text.replacen("bab", "b\u{e9}", 1)), None);
    }

    #[test]
    fn what_is_not_public_research_is_refused_by_rule() {
        for (text, rule) in [
            ("see /home/owner/project/src/main.rs", "rule=path"),
            ("C:\\Users\\x", "rule=path"),
            ("-----BEGIN OPENSSH PRIVATE KEY-----", "rule=key_block"),
            ("the key is sk-key-in-play ok", "rule=secret"),
            ("token ghp_A1b2C3d4E5f6G7h8I9j0K1l2M3n4", "rule=token"),
            ("   ", "empty"),
        ] {
            let why = entry(text).unwrap_err().to_string();
            assert!(why.contains(rule), "{text}: {why}");
            assert!(!why.contains("sk-key-in-play"), "{why}");
        }
        // A digest may be cited.
        entry(&format!("chain head {}", hex(&Digest32([0xab; 32])))).unwrap();
        for source in [
            "http://example.com/x",
            "/home/owner/notes.txt",
            "file:///etc/passwd",
            "https://127.0.0.1/x",
            "https://intranet/x",
            "https://box.local/x",
            "https://u:p@example.com/",
            "https://exa mple.com/",
        ] {
            assert!(
                ResearchEntry::new(source, "2026-12-20", R, "a finding", &[]).is_err(),
                "{source}"
            );
        }
        for date in [
            "2026-13-01",
            "2026-02-30",
            "26-12-20",
            "1999-01-01",
            "2026-1-01",
        ] {
            assert!(
                ResearchEntry::new("https://a.example/", date, R, "x", &[]).is_err(),
                "{date}"
            );
        }
        assert!(ResearchEntry::new("https://a.example/", "2024-02-29", R, "x", &[]).is_ok());
        let zero = ResearchEntry::new("https://a.example/", "2026-12-20", Digest32::ZERO, "x", &[]);
        assert!(zero.unwrap_err().to_string().contains("receipt=zero"));
    }

    #[test]
    fn an_older_entry_version_is_refused_naming_both() {
        let mut b = entry("x y").unwrap().encode();
        b[4] = 0;
        let why = ResearchEntry::decode(&b).unwrap_err().to_string();
        assert!(
            why.contains("found_version=0") && why.contains("supported_version=1"),
            "{why}"
        );
        let mut c = entry("x y").unwrap().encode();
        c.push(0);
        assert!(ResearchEntry::decode(&c).is_err());
    }

    fn payload(e: &ResearchEntry, edit: impl Fn(&mut String)) -> (String, om_json::Node) {
        let mut s = format!(
            "{{\"schema\":1,\"entry\":\"{}\",\"source\":\"{}\",\"date_read\":\"{}\",\"receipt\":\"{}\",\"text\":\"{}\",\"supersedes\":[]}}",
            hex(&e.identity()),
            e.source(),
            e.date_read(),
            hex(&e.receipt()),
            e.text()
        );
        edit(&mut s);
        let node = om_json::parse(s.as_bytes()).unwrap();
        (e.point().text(), node)
    }

    #[test]
    fn planted_points_are_refused() {
        let e = entry("BM25 ranks by term statistics.").unwrap();
        let (id, ok) = payload(&e, |_| {});
        let hit = check_payload(&id, &ok).unwrap();
        assert_eq!((hit.point, hit.receipt), (e.point(), R));
        // A point without a receipt.
        let (id, p) = payload(&e, |s| {
            *s = s.replace(&format!("\"receipt\":\"{}\",", hex(&R)), "")
        });
        assert!(check_payload(&id, &p)
            .unwrap_err()
            .to_string()
            .contains("no receipt"));
        let (id, p) = payload(&e, |s| *s = s.replace(&hex(&R), &hex(&Digest32::ZERO)));
        assert!(check_payload(&id, &p)
            .unwrap_err()
            .to_string()
            .contains("no receipt"));
        // A changed summary.
        let (id, p) = payload(&e, |s| *s = s.replace("term statistics", "something else"));
        assert!(check_payload(&id, &p)
            .unwrap_err()
            .to_string()
            .contains("changed after admission"));
        // An older schema.
        let (id, p) = payload(&e, |s| *s = s.replace("\"schema\":1", "\"schema\":0"));
        let why = check_payload(&id, &p).unwrap_err().to_string();
        assert!(
            why.contains("found_schema=0") && why.contains("supported_schema=1"),
            "{why}"
        );
        // Another point's id.
        let other = entry("another").unwrap().point().text();
        let (_, p) = payload(&e, |_| {});
        assert!(check_payload(&other, &p).is_err());
    }
}
