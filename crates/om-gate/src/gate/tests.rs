//! The gate's log: what stands in it, what it refuses to be, and that nothing
//! is admitted that is not in it.
//!
//! Provenance: written in this repository (2026-12-23 and 24, packets SEC-1
//! and HARDEN-1; moved here from `om-server` by packet GATE).

use super::*;
use crate::decision::Presented;
use crate::decision::MAX_DECISION_BYTES;
use crate::policy::decide;
use crate::policy::MAX_TOKEN_BYTES;
use crate::testing::{bearer, file_of, for_all, gated, one, people, Class, Dir, TOKEN, VIEWER};
use crate::verify::verify_log;
use crate::{CredentialDigest, Role, Who};
use std::fs::OpenOptions;

/// The frames of a log that verifies to `head` by its own policy.
fn count(bytes: &[u8], head: &Digest32) -> Result<u64, String> {
    let found = verify_log(bytes, None, head).map_err(|e| e.to_string())?;
    Ok(found.frames)
}

/// One decision, which the log has room for whatever the rate.
fn record(gate: &Gate<Class>, route: Class, shown: Shown<'_>) -> Result<Checked<Class>, OmError> {
    let checked = gate.check(route, shown, std::time::Instant::now())?;
    assert!(checked.decision().is_some(), "counted and not written");
    Ok(checked)
}

fn written_at(gate: &Gate<Class>, route: Class, shown: Shown<'_>, now: std::time::Instant) -> bool {
    gate.check(route, shown, now).unwrap().decision().is_some()
}

fn fill(gate: &Gate<Class>) {
    let right = bearer(TOKEN);
    let wrong = bearer(b"not-it");
    for (route, shown) in [
        (Class::Health, Shown::Absent),
        (Class::Generate, Shown::One(&right)),
        (Class::Generate, Shown::One(&wrong)),
        (Class::Unknown, Shown::Many),
        (Class::Describe, Shown::Absent),
    ] {
        record(gate, route, shown).unwrap();
    }
}

#[test]
fn auth_log_verifies_and_every_changed_byte_is_refused() {
    let dir = Dir::new("log");
    let path = dir.0.join("auth.log");
    let gate = gated(&path).unwrap();
    fill(&gate);
    let (frames, head) = gate.finish().unwrap();
    assert_eq!(frames, 5);
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(count(&bytes, &head), Ok(5));
    assert_eq!(
        std::fs::read_to_string(head_path(&path)).unwrap(),
        format!("{head}\n")
    );
    for n in 0..bytes.len() {
        assert!(count(&bytes[..n], &head).is_err());
    }
    // Another head, and the head of a log with no frame.
    assert!(count(&bytes, &Digest32::ZERO).is_err());
    let header = log_header(gate.policy());
    assert!(count(&header, &Digest32::ZERO).is_err());
    assert_eq!(count(&header, &sha256(&header)), Ok(0));
    // The principals it ran under, and what is not quite them: another token,
    // another name, another role, one more.
    let given = |lines: &[(Role, &str, &[u8])]| {
        let given = Principals::parse(file_of(lines).as_bytes()).unwrap();
        verify_log(&bytes, Some(&given), &head).map_err(|e| e.to_string())
    };
    let ci = (Role::Operator, "ci", TOKEN);
    assert_eq!(given(&[ci]).unwrap().frames, 5);
    for other in [
        &[(Role::Operator, "ci", VIEWER)][..],
        &[(Role::Operator, "cd", TOKEN)],
        &[(Role::Owner, "ci", TOKEN)],
        &[ci, (Role::Viewer, "wall", VIEWER)],
    ] {
        let e = given(other).unwrap_err();
        assert!(e.contains("ran under other principals"), "{e}");
    }
    // What a person has to know of a refused log: where it breaks. A name in
    // its header changed; a frame cut short; a length that is not the body's.
    let at_byte = |i: usize, to: u8| {
        let mut b = bytes.clone();
        b[i] = to;
        count(&b, &head).unwrap_err()
    };
    let ci = header.windows(3).position(|w| w == b"\x02ci").unwrap();
    let mut renamed = bytes.clone();
    renamed[ci + 1] = b'd';
    let under = Principals::parse(file_of(&[(Role::Operator, "ci", TOKEN)]).as_bytes()).unwrap();
    for given in [None, Some(&under)] {
        let e = verify_log(&renamed, given, &head).unwrap_err().to_string();
        assert!(
            e.contains("frame 0: it does not follow the log's header"),
            "{e}"
        );
    }
    let e = count(&bytes[..bytes.len() - 5], &head).unwrap_err();
    assert!(e.contains("frame 4: input ends inside a field"), "{e}");
    // A log of the version before this one is refused by its version, which is
    // said beside the one that is read.
    let at = LOG_MAGIC.len();
    for old in [0, 1, 3] {
        let e = at_byte(at, old);
        let words = format!("unknown log version {old}, this build reads 2 (offset={at})");
        assert!(e.contains(&words), "{e}");
    }
    let e = at_byte(header.len(), 0);
    let start = format!(
        "frame 0: its digest is not its body's (offset={})",
        header.len()
    );
    assert!(e.contains(&start), "{e}");
}

/// Every single bit of a log that holds every way to show a credential and
/// every verdict, changed in turn: none verifies to the head.
#[test]
fn auth_log_no_single_changed_bit_verifies() {
    let dir = Dir::new("bits");
    let path = dir.0.join("auth.log");
    let gate = Gate::<Class>::open(&people(), &path).unwrap();
    let (right, viewer, wrong) = (bearer(TOKEN), bearer(VIEWER), bearer(b"not-it"));
    let long = bearer(&[b'a'; MAX_TOKEN_BYTES + 1]);
    for (route, shown) in [
        (Class::Health, Shown::Absent),
        (Class::Generate, Shown::One(&right)),
        (Class::Generate, Shown::Absent),
        (Class::Generate, Shown::Many),
        (Class::Generate, Shown::One(&long)),
        (Class::Generate, Shown::One(&wrong)),
        (Class::Generate, Shown::One(&viewer)),
    ] {
        record(&gate, route, shown).unwrap();
    }
    let open = for_all(&dir.0.join("open.log")).unwrap();
    record(&open, Class::Generate, Shown::Absent).unwrap();
    for (gate, path) in [(&gate, &path), (&open, &dir.0.join("open.log"))] {
        let (_, head) = gate.finish().unwrap();
        let mut bytes = std::fs::read(path).unwrap();
        assert!(count(&bytes, &head).is_ok());
        for i in 0..bytes.len() {
            for bit in 0..8 {
                bytes[i] ^= 1 << bit;
                assert!(count(&bytes, &head).is_err(), "byte {i} bit {bit}");
                bytes[i] ^= 1 << bit;
            }
        }
    }
}

/// A log of a server that served everyone is not one of other principals.
#[test]
fn gate_an_open_log_held_to_a_file_says_that_it_ran_open() {
    let dir = Dir::new("ran-open");
    let path = dir.0.join("auth.log");
    let gate = for_all(&path).unwrap();
    record(&gate, Class::Generate, Shown::Absent).unwrap();
    let (_, head) = gate.finish().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(count(&bytes, &head), Ok(1));
    let e = verify_log(&bytes, Some(&one()), &head).unwrap_err();
    assert!(e.to_string().contains("the log ran open"), "{e}");
}

/// R15, finding 3: one frame in the middle changed and its own digest made
/// right again. Only the link of the next frame shows it.
#[test]
fn auth_log_a_frame_rewritten_whole_breaks_the_chain() {
    let dir = Dir::new("link");
    let path = dir.0.join("auth.log");
    let gate = for_all(&path).unwrap();
    for route in [Class::Generate, Class::Health, Class::Generate] {
        record(&gate, route, Shown::Absent).unwrap();
    }
    let (_, head) = gate.finish().unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    let mut at = log_header(gate.policy()).len();
    let mut spans = Vec::new();
    while at < bytes.len() {
        let len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        spans.push(at + 4..at + 4 + len);
        at += 4 + len + 32;
    }
    assert_eq!(spans.len(), 3);
    let own = |b: &mut Vec<u8>, n: usize, route: Class| {
        let body = &b[spans[n].clone()];
        let mut d = DecisionBody::decode_at(body, 0, 4).unwrap();
        d.route = tag_of(route).unwrap();
        let body = d.encode();
        assert_eq!(body.len(), spans[n].len());
        let end = spans[n].end;
        b[spans[n].clone()].copy_from_slice(&body);
        b[end..end + 32].copy_from_slice(&sha256(&body).0);
    };
    own(&mut bytes, 0, Class::Generate);
    assert_eq!(count(&bytes, &head), Ok(3));
    own(&mut bytes, 0, Class::Describe);
    let e = count(&bytes, &head).unwrap_err();
    assert!(e.contains("frame 1: it does not follow"), "{e}");
}

/// R15, finding 7: a log that is removed, cut, added to or moved while the
/// server runs.
#[test]
fn auth_a_log_taken_from_under_the_gate_is_noticed() {
    type Take = fn(&Path);
    let cases: [(&str, Take); 4] = [
        ("removed", |p| std::fs::remove_file(p).unwrap()),
        ("cut", |p| {
            let f = OpenOptions::new().write(true).open(p).unwrap();
            f.set_len(0).unwrap();
        }),
        ("added", |p| {
            let mut f = OpenOptions::new().append(true).open(p).unwrap();
            f.write_all(b"x").unwrap();
        }),
        ("moved", |p| {
            std::fs::rename(p, p.with_extension("1")).unwrap();
            std::fs::write(p, b"").unwrap();
        }),
    ];
    for (name, take) in cases {
        let dir = Dir::new(name);
        let path = dir.0.join("auth.log");
        let gate = for_all(&path).unwrap();
        let ask = || record(&gate, Class::Generate, Shown::Absent);
        ask().unwrap();
        take(&path);
        // A moved log is still written to; the stop says that it moved.
        assert_eq!(ask().is_ok(), name == "moved", "{name}");
        let e = gate.finish().unwrap_err().to_string();
        assert!(e.contains("no head is written"), "{name}: {e}");
        assert!(!head_path(&path).exists(), "{name}");
    }
}

/// A log whose every digest and link is right, but whose third verdict
/// admits what the policy denies, or whose frames are swapped: what a
/// writer with the file could make. It is refused by the rule, not by a
/// digest.
#[test]
fn auth_log_is_decided_again_not_only_hashed() {
    let policy = Policy::of::<Class>(&people()).unwrap();
    let known = CredentialDigest::of(VIEWER);
    let wrong = CredentialDigest::of(b"not-it");
    let build = |edit: &dyn Fn(&mut Vec<DecisionBody>)| {
        let mut frames = vec![
            DecisionBody {
                seq: 0,
                prev: Digest32::ZERO,
                policy: policy.digest(),
                route: 1,
                shown: Presented::Unread,
                verdict: Verdict::Admit(Who::Anonymous),
            },
            DecisionBody {
                seq: 1,
                prev: Digest32::ZERO,
                policy: policy.digest(),
                route: 3,
                shown: Presented::Bearer(wrong),
                verdict: Verdict::Deny(DenyCause::WrongCredential),
            },
        ];
        edit(&mut frames);
        let mut log = log_header(&policy);
        let mut prev = sha256(&log);
        for f in &mut frames {
            f.prev = prev;
            let body = f.encode();
            prev = sha256(&body);
            log.extend((body.len() as u32).to_le_bytes());
            log.extend(&body);
            log.extend(prev.0);
        }
        count(&log, &prev)
    };
    assert_eq!(build(&|_| {}), Ok(2));
    let says = |r: Result<u64, String>, words: &str| {
        let text = r.unwrap_err();
        assert!(text.contains(words), "{text:?} does not say {words:?}");
    };
    says(
        build(&|f| f[1].verdict = Verdict::Admit(Who::Principal(wrong))),
        "frame 1: its verdict is not what the policy decides",
    );
    // A viewer's request to generate: its own verdict stands, an admission or
    // another cause does not.
    let viewer = |verdict| {
        build(&move |f: &mut Vec<DecisionBody>| {
            (f[1].shown, f[1].verdict) = (Presented::Bearer(known), verdict)
        })
    };
    assert_eq!(viewer(Verdict::Deny(DenyCause::RoleMayNot)), Ok(2));
    for verdict in [
        Verdict::Admit(Who::Principal(known)),
        Verdict::Admit(Who::Anonymous),
        Verdict::Deny(DenyCause::WrongCredential),
    ] {
        says(
            viewer(verdict),
            "frame 1: its verdict is not what the policy decides",
        );
    }
    says(build(&|f| f[1].route = 5), "unknown route (offset=");
    says(
        build(&|f| f.swap(0, 1)),
        "frame 0: it does not follow the log's header: one of the two was changed, or it is not \
         the first frame",
    );
    says(
        build(&|f| f[1].seq = 7),
        "frame 1: it does not follow the frame before it",
    );
    says(
        build(&|f| f[0].shown = Presented::Bearer(wrong)),
        "frame 0: what it read does not fit its route",
    );
    says(
        build(&|f| f[1].shown = Presented::Unread),
        "frame 1: what it read does not fit its route",
    );
    says(
        build(&|f| f[1].policy = sha256(b"another policy")),
        "frame 1: it was decided under another policy",
    );
}

#[test]
fn auth_log_is_written_once_and_for_its_owner() {
    let dir = Dir::new("once");
    let path = dir.0.join("auth.log");
    let gate = for_all(&path).unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
    let again = for_all(&path).unwrap_err();
    assert!(again.to_string().contains("not empty"), "{again}");
    gate.finish().unwrap();
    assert!(gate.finish().is_err(), "a head is written once");
    // A connection that outlived the drain is not decided on any more.
    let late = record(&gate, Class::Health, Shown::Absent).unwrap_err();
    assert!(late.to_string().contains("the log is closed"), "{late}");
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(count(&bytes, &gate.head().1), Ok(0));
    // The log moved away and its head left behind.
    std::fs::remove_file(&path).unwrap();
    let stale = for_all(&path).unwrap_err();
    assert!(stale.to_string().contains("earlier log"), "{stale}");
    // An empty file no other account has a right on is taken (one that
    // stood open is refused: `auth_log_is_refused_as_it_stands`).
    let empty = dir.0.join("empty.log");
    File::create(&empty).unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&empty, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    assert!(for_all(&empty).is_ok());
    assert!(for_all(&dir.0).is_err());
}

/// Second review, finding SP-5. Anything at the name of the log's head
/// stops the start, a link that points nowhere too: the head is made as
/// a new file at shutdown, and a link there let the server serve its
/// whole run and end with no head. Control: with the link gone the same
/// log opens.
#[test]
fn auth_log_head_name_holds_nothing_at_the_start_not_even_a_link_to_nowhere() {
    let dir = Dir::new("head-link");
    let path = dir.0.join("auth.log");
    let head = head_path(&path);
    let kept = dir.0.join("kept");
    std::fs::write(&kept, b"kept\n").unwrap();
    for target in [dir.0.join("nowhere"), kept.clone()] {
        std::os::unix::fs::symlink(&target, &head).unwrap();
        let e = gated(&path).unwrap_err().to_string();
        assert!(
            e.contains("auth.log.head: a link") && e.contains("remove it or name another log"),
            "{e}"
        );
        // Refused before the log was made, and nothing was written
        // through the link.
        assert!(
            std::fs::symlink_metadata(&path).is_err(),
            "the log was made"
        );
        assert!(std::fs::symlink_metadata(dir.0.join("nowhere")).is_err());
        assert_eq!(std::fs::read(&kept).unwrap(), b"kept\n");
        std::fs::remove_file(&head).unwrap();
    }
    let gate = gated(&path).unwrap();
    gate.finish().unwrap();
    assert!(std::fs::symlink_metadata(&head).unwrap().is_file());
}

/// Second review, findings SP-3 and SP-4. A log that is refused is
/// refused as it stands: an earlier log keeps the mode its operator
/// gave it (a group's read for a log shipper) and its bytes, and an
/// empty file that other accounts can read is not closed and taken,
/// because whoever opened it before the start would go on reading it.
/// Control: an empty file closed to others is taken, and a name nothing
/// stands at is made closed.
#[test]
fn auth_log_is_refused_as_it_stands() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Dir::new("as-it-stands");
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o7777;
    let with_mode = |name: &str, bytes: &[u8], mode: u32| {
        let path = dir.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        path
    };
    // (a) An earlier log, readable by its group.
    let earlier = with_mode("earlier.log", b"an earlier log\n", 0o640);
    let e = gated(&earlier).unwrap_err().to_string();
    assert!(e.contains("not empty; a log is written once"), "{e}");
    assert_eq!(mode(&earlier), 0o640);
    assert_eq!(std::fs::read(&earlier).unwrap(), b"an earlier log\n");
    // (b) An empty file made ready beforehand, readable by everyone.
    for open in [0o644, 0o660, 0o604] {
        let ready = with_mode(&format!("ready-{open:o}.log"), b"", open);
        let e = gated(&ready).unwrap_err().to_string();
        assert!(
            e.contains(&format!(
                "the file can be read or written by other accounts (mode {open:04o})"
            )) && e.contains("would read every decision written to it")
                && e.contains("remove it and the gate makes it closed (mode 0600)"),
            "{e}"
        );
        assert_eq!(mode(&ready), open);
        assert_eq!(std::fs::read(&ready).unwrap(), b"");
        assert!(std::fs::symlink_metadata(head_path(&ready)).is_err());
    }
    // (c) The control: closed to others it is taken, and what is not
    // there is made closed.
    let closed = with_mode("closed.log", b"", 0o600);
    drop(gated(&closed).unwrap());
    assert_eq!(mode(&closed), 0o600);
    let header = log_header(&Policy::of::<Class>(&one()).unwrap());
    assert_eq!(std::fs::read(&closed).unwrap(), header);
    let made = dir.0.join("made.log");
    drop(gated(&made).unwrap());
    assert_eq!(mode(&made), 0o600);
}

/// Second review, finding SP-4, the case the first look cannot see: the
/// name changed between that look and the open, and the shared rule
/// closed a file that stood open. The gate does not take it. The rule
/// has set its mode by then, which the refusal says. Control: a file
/// that was closed, and one the rule makes, are handed back.
#[test]
fn auth_log_the_rule_had_to_close_is_not_taken() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Dir::new("closed-late");
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o7777;
    let open = dir.0.join("open.log");
    std::fs::write(&open, b"").unwrap();
    std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o644)).unwrap();
    let e = open_own_log(&open).unwrap_err().to_string();
    assert!(
        e.contains("could be read or written by other accounts when the gate opened it")
            && e.contains("its mode is 0600 now")
            && e.contains("remove it and the gate makes it closed"),
        "{e}"
    );
    assert_eq!(mode(&open), 0o600);
    // The same file, closed now, and a name nothing stands at.
    assert!(open_own_log(&open).is_ok());
    let new = dir.0.join("new.log");
    assert!(open_own_log(&new).is_ok());
    assert_eq!(mode(&new), 0o600);
}

/// Third review, finding R3-1. A log named with a separator after it
/// (`FILE/`, `FILE/.`) is the log `FILE`, and is held to the same looks.
/// With the name as given both looks passed, because the system answers
/// that `FILE` is not a directory: an earlier log and an empty file that
/// stood open were set to mode 0600 by the open and then refused, and a
/// new log served its run and ended with no head, which was looked for
/// at `FILE/.head`. Control: the same three with the plain name, the
/// first turn of the loop.
#[test]
fn auth_log_named_with_a_trailing_separator_is_the_same_log() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Dir::new("trailing");
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o7777;
    let with_mode = |name: String, bytes: &[u8], mode: u32| {
        let path = dir.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        path
    };
    // The name as it is given on the command line.
    let given = |path: &Path, tail: &str| {
        let mut name = path.as_os_str().to_owned();
        name.push(tail);
        PathBuf::from(name)
    };
    for (n, tail) in ["", "/", "/."].into_iter().enumerate() {
        // An earlier log, readable by its group: refused as not empty,
        // by its plain name, with its mode and bytes as they were.
        let earlier = with_mode(format!("earlier-{n}.log"), b"an earlier log\n", 0o640);
        let e = gated(&given(&earlier, tail)).unwrap_err().to_string();
        assert!(
            e.contains(&format!(
                "earlier-{n}.log: the file is not empty; a log is written once"
            )),
            "{tail:?}: {e}"
        );
        assert_eq!(mode(&earlier), 0o640, "{tail:?}");
        assert_eq!(
            std::fs::read(&earlier).unwrap(),
            b"an earlier log\n",
            "{tail:?}"
        );
        // An empty file readable by everyone: refused with its mode
        // named, and not closed.
        let ready = with_mode(format!("ready-{n}.log"), b"", 0o644);
        let e = gated(&given(&ready, tail)).unwrap_err().to_string();
        assert!(
            e.contains(&format!(
                "ready-{n}.log: the file can be read or written by other accounts (mode 0644)"
            )),
            "{tail:?}: {e}"
        );
        assert_eq!(mode(&ready), 0o644, "{tail:?}");
        assert!(
            std::fs::symlink_metadata(head_path(&ready)).is_err(),
            "{tail:?}"
        );
        // A new log: opened, closed to others, and its head is written
        // beside it under the plain name.
        let new = dir.0.join(format!("new-{n}.log"));
        let gate = gated(&given(&new, tail)).unwrap();
        assert_eq!(mode(&new), 0o600, "{tail:?}");
        // The gate says the name it keeps, which is the plain one
        // (fourth review, finding S4-5).
        assert_eq!(gate.path(), new, "{tail:?}");
        fill(&gate);
        let (frames, head) = gate
            .finish()
            .unwrap_or_else(|e| panic!("{tail:?}: no head: {e}"));
        assert_eq!(frames, 5, "{tail:?}");
        assert_eq!(
            std::fs::read_to_string(dir.0.join(format!("new-{n}.log.head"))).unwrap(),
            format!("{head}\n"),
            "{tail:?}"
        );
        let bytes = std::fs::read(&new).unwrap();
        assert_eq!(count(&bytes, &head), Ok(5), "{tail:?}");
    }
}

/// Third review, finding R3-1, the look at the head's name. Every error
/// but "nothing is there" passed that look. A log whose name the system
/// takes and whose head's name it does not (251 bytes, 256 with `.head`
/// where a name has 255 at most) started, served, and ended with no
/// head. It is refused at the start, by the head's name and with the
/// system's error, before the log is made. Control: one byte shorter the
/// head's name fits, the log opens and its head is written.
///
/// Fourth review, finding S4-6. The case stands on a file name of at
/// most 255 bytes, and the test took that for granted: on a file system
/// with another limit it failed with the system's error. The limit of
/// the test's own folder is asked first, with a name of 255 bytes and
/// one of 256 made there. Where 255 is not the limit the case cannot be
/// made as written, and the test says so and returns.
#[test]
fn auth_log_whose_head_name_cannot_be_looked_at_is_refused_at_the_start() {
    let dir = Dir::new("head-name");
    let made = |bytes: usize| {
        let name = dir.0.join("n".repeat(bytes));
        let made = File::create(&name).map(drop);
        let _ = std::fs::remove_file(&name);
        made
    };
    let (fits, over) = (made(255), made(256));
    let too_long = |e: &std::io::Error| e.kind() == std::io::ErrorKind::InvalidFilename;
    if fits.is_err() || !over.as_ref().is_err_and(too_long) {
        let found = |made: &std::io::Result<()>| match made {
            Ok(()) => "was made".to_string(),
            Err(e) => format!("was refused ({e})"),
        };
        eprintln!(
            "NOT CHECKED (machine): a sign-in log whose head's name the system does not \
             take is refused at the start. The case needs a folder whose file names end at \
             255 bytes; in {} a name of 255 bytes {} and a name of 256 bytes {}. Run this \
             test with its temporary folder (TMPDIR) on a file system with that limit \
             (ext4, tmpfs, APFS).",
            dir.0.display(),
            found(&fits),
            found(&over)
        );
        return;
    }
    let long = dir.0.join("l".repeat(251));
    let system = std::fs::symlink_metadata(head_path(&long))
        .expect_err("a name of 256 bytes is one this file system takes")
        .to_string();
    let e = gated(&long).unwrap_err().to_string();
    assert!(
        e.contains(".head: cannot look at the name of this log's head")
            && e.contains(&system)
            && e.contains("name a log whose head can be written beside it"),
        "{e} (the system's error: {system})"
    );
    assert!(
        std::fs::symlink_metadata(&long).is_err(),
        "the log was made"
    );
    let fits = dir.0.join("l".repeat(250));
    let gate = gated(&fits).unwrap();
    gate.finish().unwrap();
    assert!(std::fs::symlink_metadata(head_path(&fits))
        .unwrap()
        .is_file());
}

/// A panic while the log is held may have left it anywhere.
#[test]
fn auth_admits_nothing_after_a_panic_with_the_log() {
    let dir = Dir::new("panic");
    let gate = for_all(&dir.0.join("auth.log")).unwrap();
    record(&gate, Class::Health, Shown::Absent).unwrap();
    std::thread::scope(|s| {
        let held = s.spawn(|| {
            let _log = gate.log.lock().unwrap();
            panic!("this test's own");
        });
        assert!(held.join().is_err());
    });
    let after = record(&gate, Class::Health, Shown::Absent).unwrap_err();
    assert!(after.to_string().contains("lost to a panic"), "{after}");
    assert_eq!(gate.head().0, 1);
}

/// Packet HARDEN-1. Under a token, callers with no right credential get
/// 256 frames at once and 32 a second after that
/// ([`RefusalRate::STATED`]); the rest are counted. The operator is written through all of it,
/// and the log still verifies.
#[test]
fn auth_a_flood_without_the_credential_is_counted_not_written() {
    use std::time::{Duration, Instant};
    let dir = Dir::new("flood");
    let path = dir.0.join("auth.log");
    let gate = gated(&path).unwrap();
    let (right, wrong) = (
        bearer(TOKEN),
        bearer(b"not-the-token-of-this-server-at-all"),
    );
    let t0 = Instant::now();
    let mut written = 0u64;
    let mut spared = (0u64, 0u64);
    // 4,000 at one instant: refusals on a gated route, and the public one.
    for i in 0..4000u32 {
        let (route, shown) = match i % 4 {
            0 => (Class::Generate, Shown::One(&wrong)),
            1 => (Class::Unknown, Shown::Absent),
            2 => (Class::Describe, Shown::Many),
            _ => (Class::Health, Shown::Absent),
        };
        let checked = gate.check(route, shown, t0).unwrap();
        if let Some((seq, _)) = checked.decision() {
            assert_eq!(seq, written);
            written += 1;
            continue;
        }
        // A public route is served; anything else is refused.
        match checked.pass(()) {
            Ok(admitted) => {
                assert_eq!(route, Class::Health);
                assert_eq!(admitted.decision(), None);
                spared.0 += 1;
            }
            Err(cause) => {
                assert_ne!(route, Class::Health);
                assert_eq!(
                    Verdict::Deny(cause),
                    decide(gate.policy(), tag_of(route).unwrap(), &presented(shown))
                );
                spared.1 += 1;
            }
        }
    }
    assert_eq!(written, u64::from(RefusalRate::STATED.burst));
    assert_eq!(spared.0 + spared.1, 4000 - written);
    assert!(spared.0 > 0 && spared.1 > 0);
    assert_eq!(gate.unrecorded(), 4000 - written);

    // The operator is recorded while the rate has no room at all.
    for _ in 0..500 {
        let checked = gate.check(Class::Generate, Shown::One(&right), t0).unwrap();
        assert!(
            checked.decision().is_some(),
            "the operator's admission was not written"
        );
        assert!(matches!(checked.verdict, Verdict::Admit(Who::Principal(_))));
        written += 1;
    }
    assert_eq!(
        gate.unrecorded(),
        4000 - u64::from(RefusalRate::STATED.burst)
    );

    // One second gives back the rate, an hour gives back the burst and no
    // more, and a clock read backwards gives nothing.
    let after = |d: Duration, asks: u32| {
        (0..asks)
            .filter(|_| written_at(&gate, Class::Generate, Shown::Absent, t0 + d))
            .count() as u32
    };
    assert_eq!(after(Duration::from_millis(999), 100), 31);
    assert_eq!(after(Duration::from_millis(1000), 100), 1);
    assert_eq!(after(Duration::from_secs(2), 100), 32);
    assert_eq!(after(Duration::from_secs(1), 100), 0);
    assert_eq!(after(Duration::from_secs(3600), 1000), 256);

    let (frames, head) = gate.head();
    assert_eq!(frames, written + 31 + 1 + 32 + 256);
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(count(&bytes, &head), Ok(frames));
    assert!(
        (bytes.len() as u64) < 1200 * (4 + MAX_DECISION_BYTES as u64 + 32),
        "a flood of 5,900 requests wrote {} bytes",
        bytes.len()
    );
}

/// HARDEN-1 review, SE-1. The rate is kept however often it is asked
/// for: a caller asking every 100 microseconds, ten times in each
/// millisecond the bucket counts in, is still written at the stated rate
/// once the burst is gone. Before the fix every one of those calls dropped
/// the part of a millisecond it had not counted, and this wrote the burst
/// and nothing after it.
#[test]
fn auth_a_flood_faster_than_the_clock_counts_is_written_at_the_rate() {
    use std::time::{Duration, Instant};
    for (step_us, seconds) in [(100u64, 2u64), (250, 2), (999, 3), (1500, 3), (7, 1)] {
        let dir = Dir::new(&format!("fast-flood-{step_us}"));
        let path = dir.0.join("auth.log");
        let gate = gated(&path).unwrap();
        let t0 = Instant::now();
        let asks = seconds * 1_000_000 / step_us;
        let mut written = 0u64;
        for n in 0..=asks {
            let now = t0 + Duration::from_micros(n * step_us);
            let checked = gate.check(Class::Generate, Shown::Absent, now).unwrap();
            match checked.decision() {
                Some((seq, _)) => {
                    assert_eq!(seq, written);
                    written += 1;
                }
                None => assert!(checked.pass(()).is_err()),
            }
        }
        // The burst, then the rate for the whole seconds that passed; the
        // last ask falls within one step of the end, so at most one frame
        // of the rate is still owed.
        let owed = u64::from(RefusalRate::STATED.burst)
            + seconds * u64::from(RefusalRate::STATED.per_second);
        assert!(
            (owed - 1..=owed).contains(&written),
            "every {step_us} us for {seconds} s: {written} written, {owed} owed"
        );
        assert_eq!(gate.unrecorded(), asks + 1 - written);
        let (frames, head) = gate.head();
        assert_eq!(frames, written);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(count(&bytes, &head), Ok(frames));
    }
}

#[test]
fn auth_a_rate_of_nothing_is_refused_and_a_stated_one_is_kept() {
    let dir = Dir::new("rate");
    let path = dir.0.join("auth.log");
    for (per_second, burst) in [(0, 1), (1, 0), (0, 0)] {
        let rate = RefusalRate { per_second, burst };
        let e = Gate::<Class>::open_at_rate(&one(), &path, rate).unwrap_err();
        assert!(e.to_string().contains("may not be zero"), "{e}");
        assert!(!path.exists(), "a refused gate made its log");
    }
    let rate = RefusalRate {
        per_second: 2,
        burst: 3,
    };
    let gate = Gate::<Class>::open_at_rate(&one(), &path, rate).unwrap();
    assert_eq!(gate.rate(), rate);
    let now = std::time::Instant::now();
    let written = (0..10)
        .filter(|_| written_at(&gate, Class::Generate, Shown::Absent, now))
        .count();
    assert_eq!((written, gate.unrecorded()), (3, 7));
    let other = Dir::new("rate-stated");
    let stated = gated(&other.0.join("auth.log")).unwrap();
    assert_eq!(stated.rate(), RefusalRate::STATED);
}

/// Under an open policy the record is of everyone who was served, and
/// serving is what bounds it: no decision is left out.
#[test]
fn auth_an_open_gate_writes_every_decision_at_any_rate() {
    let dir = Dir::new("open-rate");
    let gate = for_all(&dir.0.join("auth.log")).unwrap();
    let now = std::time::Instant::now();
    for i in 0..1000u64 {
        let got = gate.check(Class::Generate, Shown::Absent, now).unwrap();
        assert_eq!(got.decision().map(|(seq, _)| seq), Some(i));
    }
    assert_eq!(gate.unrecorded(), 0);
}

/// Packet HARDEN-1. A log that is a link, a directory or a device is
/// refused before anything is written: `/dev/null` would take every frame,
/// keep none, and the gate would go on admitting.
#[test]
fn auth_log_is_a_file_of_its_own() {
    let dir = Dir::new("regular");
    let real = dir.0.join("real.log");
    let link = dir.0.join("link.log");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    for not_a_file in [link.as_path(), dir.0.as_path(), Path::new("/dev/null")] {
        let e = gated(not_a_file).unwrap_err().to_string();
        assert!(e.contains("not a regular file"), "{e}");
    }
    // The link was not followed: nothing was made at its far end.
    assert!(!real.exists());
    std::fs::write(&real, b"").unwrap();
    // Closed to others, so that the file itself is one the gate takes.
    std::fs::set_permissions(&real, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
    let e = gated(&link).unwrap_err().to_string();
    assert!(e.contains("not a regular file"), "{e}");
    assert_eq!(std::fs::read(&real).unwrap(), b"");
    assert!(gated(&real).is_ok());
}

/// HARDEN-1 review, SE-4. The log is this account's own file: one it
/// makes is closed to others from the start, one of its own that others
/// could read is refused as it stands (second review, SP-4: it was
/// closed and taken before), and a file with a second name or of
/// another account is refused, since whoever made it ready at the name
/// could read who was refused and rewrite it.
#[test]
fn auth_log_is_this_accounts_own_and_closed_to_others() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let dir = Dir::new("own");
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o7777;
    let made = dir.0.join("made.log");
    drop(gated(&made).unwrap());
    assert_eq!(mode(&made), 0o600);
    // An empty file the operator made ready, readable by everyone.
    let ready = dir.0.join("ready.log");
    std::fs::write(&ready, b"").unwrap();
    std::fs::set_permissions(&ready, std::fs::Permissions::from_mode(0o644)).unwrap();
    let e = gated(&ready).unwrap_err().to_string();
    assert!(
        e.contains("can be read or written by other accounts (mode 0644)"),
        "{e}"
    );
    assert_eq!(mode(&ready), 0o644);
    // A second name for the file (closed to others, so that the second
    // name is what is refused).
    let (first, second) = (dir.0.join("first.log"), dir.0.join("second.log"));
    std::fs::write(&first, b"").unwrap();
    std::fs::set_permissions(&first, std::fs::Permissions::from_mode(0o600)).unwrap();
    std::fs::hard_link(&first, &second).unwrap();
    let e = gated(&first).unwrap_err().to_string();
    assert!(e.contains("a second name"), "{e}");
    assert_eq!(std::fs::read(&first).unwrap(), b"");
    if om_private::user() == Some(0) {
        for open in [0o600, 0o666] {
            let theirs = dir.0.join(format!("theirs-{open:o}.log"));
            std::fs::write(&theirs, b"").unwrap();
            std::fs::set_permissions(&theirs, std::fs::Permissions::from_mode(open)).unwrap();
            std::os::unix::fs::chown(&theirs, Some(12345), None).unwrap();
            let e = gated(&theirs).unwrap_err().to_string();
            assert!(
                e.contains("belongs to another account") && e.contains("owner uid 12345"),
                "{e}"
            );
            let after = std::fs::metadata(&theirs).unwrap();
            assert_eq!((after.uid(), after.len()), (12345, 0));
            assert!(!head_path(&theirs).exists());
        }
    } else {
        eprintln!(
            "NOT CHECKED (not root): a log file of another account is refused. Run as root \
             to check it (scripts/ci/root_tests.sh)."
        );
    }
}

/// `/dev/full` refuses every write: the right credential is not admitted,
/// the head does not move, and the gate stays shut.
#[cfg(target_os = "linux")]
#[test]
fn auth_admits_nothing_it_cannot_record() {
    let full = Path::new("/dev/full");
    let file = OpenOptions::new().append(true).open(full).unwrap();
    let policy = Policy::of::<Class>(&one()).unwrap();
    let gate = Gate::<Class>::over(policy, full, file, b"", RefusalRate::STATED);
    let right = bearer(TOKEN);
    let first = record(&gate, Class::Generate, Shown::One(&right));
    assert!(first
        .unwrap_err()
        .to_string()
        .contains("nothing is admitted"));
    assert_eq!(gate.head(), (0, sha256(b"")));
    let second = record(&gate, Class::Health, Shown::Absent);
    assert!(second
        .unwrap_err()
        .to_string()
        .contains("could not be taken back"));
    assert!(gated(full).is_err());
}

/// A disk that fills inside a frame: the part that was written is taken
/// back, so the log still ends at its head, and the gate goes on asking
/// (a disk may be freed). The limit is the shell's `ulimit -f`, put on a
/// child of this very test binary.
#[test]
fn auth_takes_back_a_frame_that_did_not_fit() {
    const LOG: &str = "OM_AUTH_TEST_LOG";
    if let Some(path) = std::env::var_os(LOG) {
        let path = PathBuf::from(path);
        let gate = gated(&path).unwrap();
        let right = bearer(TOKEN);
        let ask = || record(&gate, Class::Generate, Shown::One(&right));
        let mut admitted = 0;
        let refused = loop {
            match ask() {
                Ok(_) => admitted += 1,
                Err(e) => break e.to_string(),
            }
            assert!(admitted < 100, "the limit was never met");
        };
        assert!(refused.contains("could not be recorded"), "{refused}");
        let again = ask().unwrap_err().to_string();
        assert_eq!(again, refused, "the gate is not shut for good");
        let (frames, head) = gate.head();
        assert!(admitted > 0 && frames == admitted, "{admitted} {frames}");
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(count(&bytes, &head), Ok(admitted));
        return;
    }
    let dir = Dir::new("limit");
    let out = std::process::Command::new("sh")
        .args(["-c", "trap '' XFSZ; ulimit -f 1; exec \"$0\" \"$@\""])
        .arg(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "gate::tests::auth_takes_back_a_frame_that_did_not_fit",
        ])
        .env(LOG, dir.0.join("auth.log"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
}

/// Whoever can write the file can write another log in its place, with
/// another policy in its header and every digest right. It verifies by
/// itself. A head kept elsewhere shows it, and so do the principals it should
/// have run under; that is all that does (SEC-5).
#[test]
fn auth_log_made_anew_under_another_policy_is_shown_by_a_head_or_the_principals() {
    let dir = Dir::new("anew");
    let ask = |principals: &Principals, name: &str| {
        let path = dir.0.join(name);
        let gate = Gate::<Class>::open(principals, &path).unwrap();
        let right = bearer(VIEWER);
        record(&gate, Class::Generate, Shown::One(&right)).unwrap();
        let (_, head) = gate.finish().unwrap();
        (std::fs::read(&path).unwrap(), head)
    };
    let raised = file_of(&[(Role::Owner, "wall", VIEWER)]);
    let raised = Principals::parse(raised.as_bytes()).unwrap();
    let (_, head) = ask(&people(), "kept.log");
    let (anew, its_own) = ask(&raised, "anew.log");
    assert_eq!(count(&anew, &its_own), Ok(1));
    assert!(count(&anew, &head).unwrap_err().contains("not at the head"));
    let e = verify_log(&anew, Some(&people()), &its_own).unwrap_err();
    assert!(e.to_string().contains("other principals"), "{e}");
}

/// What a handler learns of who asked, and what is written of it: the
/// principal on an admission, nothing on a public route, and a decision about
/// a principal is a frame whatever the rate has left.
#[test]
fn gate_an_admission_names_its_principal_and_a_role_that_may_not_is_a_frame() {
    let dir = Dir::new("who");
    let rate = RefusalRate {
        per_second: 1,
        burst: 1,
    };
    let gate = Gate::<Class>::open_at_rate(&people(), &dir.0.join("auth.log"), rate).unwrap();
    let now = std::time::Instant::now();
    let ask = |route, token: Option<&[u8]>| {
        let field = token.map(bearer);
        let shown = field.as_deref().map_or(Shown::Absent, Shown::One);
        let checked = gate.check(route, shown, now).unwrap();
        (checked.decision().is_some(), checked.pass(route))
    };
    // The one frame there is for callers with no right credential.
    assert!(matches!(
        ask(Class::Describe, None),
        (true, Err(DenyCause::NoCredential))
    ));
    for (token, role, name) in [
        (VIEWER, Role::Viewer, "wall"),
        (TOKEN, Role::Operator, "ci"),
        (crate::testing::OWNER, Role::Owner, "stand-in"),
    ] {
        for route in [Class::Describe, Class::Generate, Class::Unknown] {
            let before = gate.head().0;
            let (written, passed) = ask(route, Some(token));
            assert!(written, "{name} {route:?}");
            assert_eq!(gate.head().0, before + 1);
            if role == Role::Viewer && route != Class::Describe {
                assert_eq!(passed.unwrap_err(), DenyCause::RoleMayNot);
                continue;
            }
            let admitted = passed.unwrap();
            assert_eq!(admitted.decision(), Some((before, gate.head().1)));
            let who = admitted.principal().unwrap();
            assert_eq!((who.role(), who.name()), (role, name));
            assert_eq!(who.credential(), CredentialDigest::of(token));
            assert_eq!(
                (*admitted.request(), admitted.into_request()),
                (route, route)
            );
        }
        // On a public route the credential is not read, so nobody is named.
        let (written, passed) = ask(Class::Health, Some(token));
        let admitted = passed.unwrap();
        assert!(!written && admitted.principal().is_none() && admitted.decision().is_none());
    }
    let (frames, head) = gate.head();
    assert_eq!((frames, gate.unrecorded()), (10, 3));
    let bytes = std::fs::read(dir.0.join("auth.log")).unwrap();
    assert_eq!(count(&bytes, &head), Ok(10));
}

/// A class the edge left out of its list has no tag, so nothing could be
/// written of it: it is an error and no admission, under an open gate too.
#[test]
fn gate_a_class_that_is_not_listed_is_admitted_by_nothing() {
    let dir = Dir::new("forgotten");
    let now = std::time::Instant::now();
    let right = bearer(TOKEN);
    for gate in [
        gated(&dir.0.join("one.log")).unwrap(),
        for_all(&dir.0.join("all.log")).unwrap(),
    ] {
        let e = gate.check(Class::Forgotten, Shown::One(&right), now);
        let e = e.unwrap_err().to_string();
        assert!(
            e.contains("route class Forgotten is not in this edge's list") && !e.contains("0123"),
            "{e}"
        );
        assert_eq!((gate.head().0, gate.unrecorded()), (0, 0));
    }
}

/// GAT-1. The head is made as the log is: closed to other accounts.
#[test]
fn auth_log_head_is_closed_to_others() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Dir::new("head-mode");
    let path = dir.0.join("auth.log");
    for_all(&path).unwrap().finish().unwrap();
    let head = std::fs::metadata(head_path(&path)).unwrap();
    assert_eq!(head.permissions().mode() & 0o7777, 0o600);
}

/// A stop that cannot write the head still says it: the refusal is then the
/// only place it stands.
#[test]
fn auth_a_head_that_cannot_be_written_is_said_in_the_refusal() {
    let dir = Dir::new("head-taken");
    let path = dir.0.join("auth.log");
    let gate = for_all(&path).unwrap();
    record(&gate, Class::Generate, Shown::Absent).unwrap();
    std::fs::create_dir(head_path(&path)).unwrap();
    let e = gate.finish().unwrap_err().to_string();
    let had = format!("It had 1 decisions and ended at {}", gate.head().1);
    assert!(e.contains("auth.log.head") && e.contains(&had), "{e}");
}

/// GAT-2. A log whose name in its folder cannot be synced is not written to:
/// a power cut could lose the whole log. A folder that can be written and
/// entered and not read is one that cannot be opened to be synced.
#[test]
fn auth_a_log_whose_folder_cannot_be_synced_opens_no_gate() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Dir::new("unsynced");
    let folder = dir.0.join("drop-box");
    std::fs::create_dir(&folder).unwrap();
    let mode = |m| std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(m)).unwrap();
    mode(0o300);
    if File::open(&folder).is_ok() {
        eprintln!(
            "NOT CHECKED (root): a sign-in log whose folder cannot be synced opens no gate. Run \
             as a user other than root."
        );
        return;
    }
    let got = gated(&folder.join("auth.log"));
    mode(0o700);
    let e = got.unwrap_err().to_string();
    assert!(e.contains("cannot sync the log's folder"), "{e}");
    // Nothing is left that the next start would refuse.
    assert!(gated(&folder.join("auth.log")).is_ok());
}

/// A disk that fills inside the header leaves an empty file, which the next
/// start takes, and not half a header, which it would refuse for good.
#[test]
fn auth_a_header_that_did_not_fit_is_taken_back() {
    const LOG: &str = "OM_AUTH_TEST_HEADER_LOG";
    let many = || {
        let lines: Vec<_> = (0..64u32)
            .map(|i| (format!("p{i}"), format!("token-{i}")))
            .collect();
        let lines: Vec<_> = lines
            .iter()
            .map(|(name, token)| (Role::Viewer, name.as_str(), token.as_bytes()))
            .collect();
        Principals::parse(file_of(&lines).as_bytes()).unwrap()
    };
    if let Some(path) = std::env::var_os(LOG) {
        let e = Gate::<Class>::open(&many(), Path::new(&path)).unwrap_err();
        assert!(
            e.to_string().contains("cannot write the log's header"),
            "{e}"
        );
        return;
    }
    let dir = Dir::new("header-limit");
    let path = dir.0.join("auth.log");
    let out = std::process::Command::new("sh")
        .args(["-c", "trap '' XFSZ; ulimit -f 1; exec \"$0\" \"$@\""])
        .arg(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "gate::tests::auth_a_header_that_did_not_fit_is_taken_back",
        ])
        .env(LOG, &path)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(std::fs::read(&path).unwrap(), b"");
    assert!(Gate::<Class>::open(&many(), &path).is_ok());
}

/// Two starts that find the same empty log: the one that comes second is
/// refused and writes nothing.
#[test]
fn auth_a_log_another_gate_holds_opens_no_gate() {
    let dir = Dir::new("held");
    let path = dir.0.join("auth.log");
    let (first, _) = om_private::append_own(&path).unwrap();
    first.try_lock().unwrap();
    let e = gated(&path).unwrap_err().to_string();
    assert!(e.contains("is another gate writing to it?"), "{e}");
    assert_eq!(std::fs::read(&path).unwrap(), b"");
    drop(first);
    assert!(gated(&path).is_ok());
}

/// Two gates of one policy are two logs, so they are not one gate.
#[test]
fn gate_is_equal_to_itself_alone_and_shows_no_path() {
    let dir = Dir::new("equal");
    let (a, b) = (dir.0.join("a.log"), dir.0.join("b.log"));
    let (a, b) = (gated(&a).unwrap(), gated(&b).unwrap());
    assert_eq!(a, a);
    assert_ne!(a, b);
    let digest = a.policy().digest();
    assert_eq!(
        format!("{a:?}"),
        format!("Gate {{ policy: {digest:?}, frames: 0 }}")
    );
}
