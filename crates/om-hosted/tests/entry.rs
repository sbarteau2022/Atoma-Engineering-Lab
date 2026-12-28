//! What an entry is: its bytes, its names and what is refused.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-hosted).
//! The older cases are moved whole from the unit tests of `src/entry.rs`.

use om_hosted::entry::{hex, PointId, ResearchEntry};
use om_ir::digest::Digest32;
use om_ir::OmError;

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
