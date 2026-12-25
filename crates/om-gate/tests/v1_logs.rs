//! Logs written before policy version 2 are still evidence: two that the
//! server of main `e477b35f` recorded, by real requests, verify here as they
//! did there.
//!
//! Provenance: written in this repository (2026-12-25, packet GATE,
//! prediction 1 of ONE_MIND.md §8.4.55). The fixtures were recorded with
//! `om-server` built at that commit: ten requests with curl to a server under
//! `--auth-token-env` and the same ten to one under `--auth-log` alone. The
//! token was drawn for them and guards nothing. The heads beside them are the
//! files that server wrote.

use om_gate::verify::{verify_frames, verify_log, Verified};
use om_gate::{CredentialDigest, Principals};
use om_ir::digest::{hex, unhex, Digest32};
use om_ir::OmError;
use sha2::{Digest, Sha256};

const TOKEN: &[u8] = b"fixture-token-0123456789-0123456789-ab";
const UNDER_TOKEN: &[u8] = include_bytes!("fixtures/edge-log-v1-token.log");
const OPEN: &[u8] = include_bytes!("fixtures/edge-log-v1-open.log");
/// `om-edge-log`, version, then frames: version 1 had no more of a header.
const HEADER: usize = 13;

fn digest(text: &str) -> Digest32 {
    Digest32(unhex(text.trim()).unwrap())
}

fn token_head() -> Digest32 {
    digest(include_str!("fixtures/edge-log-v1-token.log.head"))
}

fn open_head() -> Digest32 {
    digest(include_str!("fixtures/edge-log-v1-open.log.head"))
}

fn holder(role: &str, token: &[u8]) -> Principals {
    let digest = hex(&CredentialDigest::of(token).digest().0);
    let text = format!(
        "{}\nviewer another {}\n{role} held {digest}\n",
        om_gate::FILE_HEADER,
        "ab".repeat(32)
    );
    Principals::parse(text.as_bytes()).unwrap()
}

fn says(got: Result<Verified, OmError>, words: &str) {
    let text = got.unwrap_err().to_string();
    assert!(text.contains(words), "{text:?} does not say {words:?}");
}

/// The bytes up to the end of frame `n`.
fn first_frames(log: &[u8], n: usize) -> &[u8] {
    let mut at = HEADER;
    for _ in 0..n {
        let len = u32::from_le_bytes(log[at..at + 4].try_into().unwrap()) as usize;
        at += 4 + len + 32;
    }
    &log[..at]
}

#[test]
fn gate_a_log_of_the_server_before_this_crate_still_verifies() {
    let people = holder("operator", TOKEN);
    for (log, head, named, words) in [
        (
            UNDER_TOKEN,
            token_head(),
            "551f0afbd2da387da340c7b6d14306ba98966acb9be7acebea6ef5346ed6dc63",
            1,
        ),
        (
            OPEN,
            open_head(),
            "78b7f63917407cf1e6b6a8f0cc27a6a3d559d97b7f3b2b83b5050ecf5cf26c28",
            0,
        ),
    ] {
        let found = verify_log(log, None, &head).unwrap();
        assert_eq!((found.version, found.frames, found.last), (1, 10, head));
        let (digest_named, policy) = found.policy.unwrap();
        assert_eq!(digest_named, digest(named));
        assert_eq!(policy.is_open(), words == 0);
        assert_eq!(policy.table().filter(|(p, _)| p.is_some()).count(), words);
    }
    // Held to a file, the token must be one of its principals'. Version 1
    // knew no role, so none is compared.
    for role in ["viewer", "operator", "owner"] {
        assert!(verify_log(UNDER_TOKEN, Some(&holder(role, TOKEN)), &token_head()).is_ok());
    }
    let others = holder("operator", b"another-token-0123456789-0123456789");
    let none = "ran under no token of the principals given";
    says(verify_log(UNDER_TOKEN, Some(&others), &token_head()), none);
    says(
        verify_log(OPEN, Some(&people), &open_head()),
        "the log ran open",
    );
}

/// Every byte is covered: one bit of any of them changed, and the log is
/// refused by its frames alone or by the head.
#[test]
fn gate_no_byte_of_an_old_log_can_change() {
    for (log, head) in [(UNDER_TOKEN, token_head()), (OPEN, open_head())] {
        for i in 0..log.len() {
            let mut bytes = log.to_vec();
            bytes[i] ^= 1 << (i % 8);
            assert!(verify_log(&bytes, None, &head).is_err(), "byte {i}");
            assert!(verify_frames(&bytes, None).is_err(), "byte {i}");
        }
        for n in 0..log.len() {
            assert!(verify_log(&log[..n], None, &head).is_err(), "cut at {n}");
        }
        let mut longer = log.to_vec();
        longer.push(0);
        assert!(verify_log(&longer, None, &head).is_err());
        // Cut at the end of a frame it is a whole shorter log. Only the head
        // shows what is gone. (Shorter than the first admission: the next test.)
        for n in 3..10 {
            let cut = first_frames(log, n);
            says(verify_log(cut, None, &head), "not at the head given");
        }
        let nine = verify_frames(first_frames(log, 9), None).unwrap();
        assert_eq!(nine.frames, 9);
    }
}

/// A log written again under a policy nobody ran, every digest and link right:
/// the first admission shows a token, and that token's policy is not the one
/// the frames name. The rule finds nothing wrong with the verdicts, so the
/// name is what refuses it.
#[test]
fn gate_an_old_log_under_a_policy_no_token_gives_is_refused() {
    let named = verify_frames(UNDER_TOKEN, None).unwrap().policy.unwrap().0;
    let again = |of: &[u8], policy: Digest32| {
        let mut log = UNDER_TOKEN[..HEADER].to_vec();
        let mut prev = Digest32::ZERO;
        let (mut at, mut seq) = (UNDER_TOKEN.len() - of.len(), 0u64);
        while at < UNDER_TOKEN.len() {
            let len = u32::from_le_bytes(UNDER_TOKEN[at..at + 4].try_into().unwrap()) as usize;
            let mut body = UNDER_TOKEN[at + 4..at + 4 + len].to_vec();
            // Its name, version and number, then `prev`, then the policy.
            let prev_at = "om-edge-decision".len() + 2 + 8;
            assert_eq!(body[prev_at + 32..prev_at + 64], named.0);
            body[prev_at - 8..prev_at].copy_from_slice(&seq.to_le_bytes());
            body[prev_at..prev_at + 32].copy_from_slice(&prev.0);
            body[prev_at + 32..prev_at + 64].copy_from_slice(&policy.0);
            prev = Digest32(Sha256::digest(&body).into());
            log.extend((len as u32).to_le_bytes());
            log.extend(&body);
            log.extend(prev.0);
            at += 4 + len + 32;
            seq += 1;
        }
        log
    };
    let all = &UNDER_TOKEN[HEADER..];
    assert!(
        again(all, named) == UNDER_TOKEN,
        "the writer above is right"
    );
    let forged = again(all, Digest32([7; 32]));
    let none = "ran under no token of the principals given";
    says(verify_frames(&forged, Some(&holder("owner", TOKEN))), none);
    says(
        verify_frames(&forged, None),
        "holds no admission that would show which",
    );
    // Under the open policy, whose digest is that of the other recorded log,
    // from the first admission of a principal on and with that frame alone:
    // the policy is known, and it reads no credential.
    let open = verify_frames(OPEN, None).unwrap().policy.unwrap().0;
    let from = first_frames(UNDER_TOKEN, 2).len();
    let forged = again(&UNDER_TOKEN[from..], open);
    says(
        verify_frames(first_frames(&forged, 1), None),
        "frame 0: what it read does not fit its route",
    );
}

/// A log cut before its first admission holds nothing that shows its policy.
/// That is said, and the principals file answers it.
#[test]
fn gate_an_old_log_that_does_not_show_its_token_is_refused_by_name() {
    // Its frames are a public route and a refusal.
    let cut = first_frames(UNDER_TOKEN, 2);
    says(
        verify_frames(cut, None),
        "holds no admission that would show which: give the principals file",
    );
    let found = verify_frames(cut, Some(&holder("operator", TOKEN))).unwrap();
    assert_eq!(found.frames, 2);
    // Damage before the first admission is refused as damage, by the frame it
    // is in, with the file or without.
    let mut damaged = UNDER_TOKEN.to_vec();
    let second = first_frames(UNDER_TOKEN, 1).len();
    damaged[second + 40] ^= 1;
    for given in [None, Some(&holder("operator", TOKEN))] {
        says(
            verify_frames(&damaged, given),
            &format!("frame 1: its digest is not its body's (offset={second})"),
        );
    }
    // With no frame it names no policy at all, under any principals.
    for given in [None, Some(&holder("operator", TOKEN))] {
        let found = verify_frames(&UNDER_TOKEN[..HEADER], given).unwrap();
        assert_eq!(
            (found.version, found.frames, found.last),
            (1, 0, Digest32::ZERO)
        );
        assert_eq!(found.policy, None);
    }
}

/// The version is the header's and holds for the whole file.
#[test]
fn gate_the_two_versions_are_not_read_as_each_other() {
    let mut relabelled = UNDER_TOKEN.to_vec();
    relabelled[11] = 2;
    assert!(verify_frames(&relabelled, None).is_err());
    relabelled[11] = 3;
    says(
        verify_frames(&relabelled, None),
        "unknown log version (offset=11)",
    );
    // A frame that says it is of version 2 in a log of version 1.
    let at = HEADER + 4 + "om-edge-decision".len();
    let mut frame = UNDER_TOKEN.to_vec();
    frame[at] = 2;
    let body = HEADER + 4;
    let len = u32::from_le_bytes(frame[HEADER..body].try_into().unwrap()) as usize;
    let named = Sha256::digest(&frame[body..body + len]);
    frame[body + len..body + len + 32].copy_from_slice(&named);
    says(verify_frames(&frame, None), "unknown decision version");
}
